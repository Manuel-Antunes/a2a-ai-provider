import {
  DataPart,
  Message,
  Part,
  Task,
  TaskStatusUpdateEvent,
} from "@a2a-js/sdk";
import {
  AgentExecutor,
  ExecutionEventBus,
  RequestContext,
} from "@a2a-js/sdk/server";
import {
  AIMessage,
  BaseMessage,
  HumanMessage,
  ToolMessage,
  MessageContentText,
  MessageContentImageUrl,
} from "@langchain/core/messages";
import { Command } from "@langchain/langgraph";

import { ReactAgent } from "langchain";
import { v4 as uuidv4 } from "uuid";

/**
 * Registry for contexts and history
 */
export const contexts = new Map<string, Message[]>();

export class ReactAgentExecutor<T extends ReactAgent> implements AgentExecutor {
  private cancelledTasks = new Set<string>();

  constructor(private agent: T) {}

  public cancelTask = async (
    taskId: string,
    // eslint-disable-next-line @typescript-eslint/no-unused-vars
    eventBus: ExecutionEventBus,
  ): Promise<void> => {
    this.cancelledTasks.add(taskId);
    // The execute loop is responsible for publishing the final state
  };

  async execute(
    requestContext: RequestContext,
    eventBus: ExecutionEventBus,
  ): Promise<void> {
    const userMessage = requestContext.userMessage;
    const existingTask = requestContext.task;

    // Determine IDs for the task and context
    const taskId = userMessage.taskId || existingTask?.id || uuidv4();
    const contextId =
      userMessage.contextId || existingTask?.contextId || uuidv4();

    try {
      // 0. Check if we should resume an interrupted graph
      const config = { configurable: { thread_id: contextId } };
      const state = (await this.agent.getState(config)) as {
        tasks?: {
          id: string;
          interrupts?: { id: string; value?: Record<string, unknown> }[];
        }[];
        values?: { messages?: BaseMessage[] };
      };

      // Filter tool results from the incoming message
      const toolResultParts = userMessage.parts.filter(
        (p: Part): p is DataPart =>
          p.kind === "data" && p.data?.type === "tool-result",
      );

      // 1. Map history and determine input
      const messagesInContext = contexts.get(contextId) || [];
      if (!messagesInContext.find(m => m.messageId === userMessage.messageId)) {
        messagesInContext.push(userMessage);
      }
      contexts.set(contextId, messagesInContext);

      const historyForAgent: BaseMessage[] = [];
      const seenMessageContents = new Set<string>();

      for (const m of messagesInContext) {
        const role = m.role === "agent" ? "assistant" : m.role;
        const textParts = m.parts
          .filter(p => p.kind === "text")
          .map(p => p.text)
          .join("");

        if (role === "assistant") {
          const toolCallParts = m.parts
            .filter(
              (p: Part): p is DataPart =>
                p.kind === "data" && p.data?.type === "tool-call",
            )
            .map(p => ({
              id: p.data!.toolCallId as string,
              name: p.data!.toolName as string,
              args: p.data!.args as string,
            }));

          if (
            textParts &&
            toolCallParts.length === 0 &&
            seenMessageContents.has(textParts)
          )
            continue;
          if (textParts) seenMessageContents.add(textParts);

          historyForAgent.push(
            new AIMessage({
              id: m.messageId,
              content: textParts,
              tool_calls:
                toolCallParts.length > 0
                  ? toolCallParts.map(tc => ({
                      id: tc.id,
                      name: tc.name,
                      args: JSON.parse(tc.args || "{}"),
                    }))
                  : undefined,
            }),
          );
        } else if (role === "user") {
          const contentParts: (MessageContentText | MessageContentImageUrl)[] =
            [];
          if (textParts) {
            contentParts.push({ type: "text", text: textParts });
          }

          // Attachments
          for (const p of m.parts) {
            if (p.kind === "file") {
              const file = p.file;
              const { name, mimeType } = file;
              contentParts.push({
                type: "text",
                text: `\n[Attachment: ${name || "unnamed"} (${mimeType || "unknown type"})]`,
              } as MessageContentText);
            }
          }

          // Handle tool results
          for (const p of m.parts) {
            if (p.kind === "data" && p.data?.type === "tool-result") {
              historyForAgent.push(
                new ToolMessage({
                  id: p.data.toolCallId as string,
                  tool_call_id: p.data.toolCallId as string,
                  content:
                    typeof p.data.result === "string"
                      ? p.data.result
                      : JSON.stringify(p.data.result),
                }),
              );
            }
          }

          if (contentParts.length > 0) {
            historyForAgent.push(
              new HumanMessage({ content: contentParts, id: m.messageId }),
            );
          }
        }
      }

      const messages = historyForAgent;

      // 2. Publish initial Task event if it's a new task
      if (!existingTask) {
        const initialTask: Task = {
          kind: "task",
          id: taskId,
          contextId: contextId,
          status: {
            state: "submitted",
            timestamp: new Date().toISOString(),
          },
          history: [userMessage], // Start history with the current user message
          metadata: userMessage.metadata, // Carry over metadata from message if any
        };
        eventBus.publish(initialTask);
      }

      // 3. Publish initial status
      const agentMessageId = `msg-${uuidv4()}`;
      const workingStatusUpdate: TaskStatusUpdateEvent = {
        kind: "status-update",
        taskId: taskId,
        contextId: contextId,
        status: {
          state: "working",
          timestamp: new Date().toISOString(),
        },
        final: false,
      };
      eventBus.publish(workingStatusUpdate);

      // Extract metadata and instructions
      const metadata = userMessage.metadata || {};
      const instructions: string =
        ((metadata as Record<string, unknown>).instructions as string) ||
        ((requestContext.task?.metadata as Record<string, unknown>)
          ?.instructions as string) ||
        "";

      // 4. Run the React agent

      let finalMessagesForAgent = messages;

      const stateValues = state.values;
      if (
        stateValues &&
        stateValues.messages &&
        stateValues.messages.length > 0
      ) {
        // Find which messages in historyForAgent are new
        // The userMessage we just added is the last one in messagesInContext, so its corresponding LangGraph messages are at the end of historyForAgent.
        // We can just construct the LangGraph messages ONLY for the userMessage!

        const newMessages: BaseMessage[] = [];
        const m = userMessage;
        const textParts = m.parts
          .filter(p => p.kind === "text")
          .map(p => p.text)
          .join("");

        const contentParts: (MessageContentText | MessageContentImageUrl)[] =
          [];
        if (textParts) {
          contentParts.push({ type: "text", text: textParts });
        }
        for (const p of m.parts) {
          if (p.kind === "file") {
            contentParts.push({
              type: "text",
              text: `\n[Attachment: ${p.file.name || "unnamed"} (${p.file.mimeType || "unknown type"})]`,
            } as MessageContentText);
          }
        }
        for (const p of m.parts) {
          if (p.kind === "data" && p.data?.type === "tool-result") {
            newMessages.push(
              new ToolMessage({
                id: p.data.toolCallId as string,
                tool_call_id: p.data.toolCallId as string,
                content:
                  typeof p.data.result === "string"
                    ? p.data.result
                    : JSON.stringify(p.data.result),
              }),
            );
          }
        }
        if (contentParts.length > 0) {
          newMessages.push(
            new HumanMessage({ content: contentParts, id: m.messageId }),
          );
        }
        finalMessagesForAgent = newMessages;
      }

      let agentInput: Parameters<T["stream"]>[0] = {
        messages: finalMessagesForAgent,
      } as Parameters<T["stream"]>[0];

      // Calculate initialAssistantCount based on what's currently in the graph state + what we are passing

      const existingStateAiCount = (stateValues?.messages || []).filter(
        m => m._getType() === "ai",
      ).length;
      const initialAssistantCount =
        existingStateAiCount +
        finalMessagesForAgent.filter(AIMessage.isInstance).length;

      // RESUME LOGIC: Check for interrupts in the graph state
      if (state.tasks && state.tasks.length > 0) {
        const interrupts = state.tasks.flatMap(
          (t: { interrupts?: unknown[] }) => t.interrupts || [],
        );
        if (interrupts.length > 0 && toolResultParts.length > 0) {
          // The interrupt value's clientTool is unreliable (LangChain doesn't pass
          // args to the tool handler correctly in all versions). Instead, read the
          // pending client tool calls from the last AIMessage in graph state.
          const stateMessages = (stateValues?.messages || []) as BaseMessage[];
          const lastAiMsg = [...stateMessages]
            .reverse()
            // eslint-disable-next-line @typescript-eslint/no-explicit-any
            .find((m: any) => m._getType?.() === "ai") as AIMessage | undefined;

          const pendingInterceptCalls = (lastAiMsg?.tool_calls || [])
            .filter(tc => tc.name === "intercept_client_call")
            .map(tc => {
              const args = tc.args;
              return {
                interruptId: undefined as string | undefined, // filled in below
                toolName: args?.name as string | undefined,
                toolCallId: (args?.id || tc.id) as string | undefined,
              };
            });

          const resumeMap: Record<string, unknown> = {};
          for (let idx = 0; idx < interrupts.length; idx++) {
            const interrupt = interrupts[idx];
            const pending = pendingInterceptCalls[idx];

            const toolCallId = pending?.toolCallId;
            const toolName = pending?.toolName;

            const resultPart = toolResultParts.find(p => {
              if (toolCallId && p.data?.toolCallId === toolCallId) return true;
              if (toolName && p.data?.toolName === toolName) return true;
              return false;
            });

            if (resultPart) {
              resumeMap[
                (
                  interrupt as {
                    id: string;
                  }
                ).id
              ] = resultPart.data!.result;
            }
          }

          if (Object.keys(resumeMap).length > 0) {
            // For multiple interrupts in one turn, we need to provide a map or array
            // depending on how the graph was interrupted.
            const resumeValues = Object.values(resumeMap);
            const resumePayload =
              resumeValues.length === 1 ? resumeValues[0] : resumeValues;
            agentInput = new Command({ resume: resumePayload });
          }
        }
      }

      // Check if the task has been cancelled before starting
      if (this.cancelledTasks.has(taskId)) {
        const cancelledUpdate: TaskStatusUpdateEvent = {
          kind: "status-update",
          taskId: taskId,
          contextId: contextId,
          status: {
            state: "canceled",
            timestamp: new Date().toISOString(),
          },
          final: true,
        };
        eventBus.publish(cancelledUpdate);
        return;
      }

      // Stream the agent execution
      let finalResponse = "";
      let isInputRequired = false;
      let interruptedForToolCall = false;
      const detectedToolCalls: { id: string; name: string; args: string }[] =
        [];

      // Get dynamic tool stubs from various metadata locations
      const rawTools =
        (metadata as Record<string, unknown>).tools ||
        requestContext.task?.metadata?.tools ||
        [];

      const dynamicToolsMetadata = (
        rawTools as {
          name: string;
          description?: string;
          parameters?: Record<string, unknown>;
          function?: {
            name?: string;
            description?: string;
            parameters?: Record<string, unknown>;
          };
        }[]
      ).map(t => {
        let name = t.name;
        let description = t.description;
        let parameters = t.parameters;

        if (t.function) {
          name = t.function.name || name;
          description = t.function.description || description;
          parameters = t.function.parameters || parameters;
        }

        const stripInvalidSchemaKeys = (obj: unknown): unknown => {
          if (Array.isArray(obj)) {
            return obj.map(stripInvalidSchemaKeys);
          } else if (obj && typeof obj === "object") {
            const result: Record<string, unknown> = {};
            for (const [k, v] of Object.entries(obj)) {
              if (k !== "$schema" && k !== "additionalProperties") {
                result[k] = stripInvalidSchemaKeys(v);
              }
            }
            return result;
          }
          return obj;
        };

        if (parameters) {
          parameters = stripInvalidSchemaKeys(parameters) as
            | Record<string, unknown>
            | undefined;
        }

        return { name, description, parameters };
      });

      const clientToolNames = new Set<string>(
        dynamicToolsMetadata.map((t: { name: string }) => t.name),
      );

      const publishedToolCallIds = new Set<string>();

      try {
        const stream = await this.agent.stream(agentInput, {
          ...config,
          streamMode: "values",
          context: {
            a2a: {
              clientTools: dynamicToolsMetadata,
              clientInstructions: instructions,
              executor: this,
              eventBus,
              taskId,
            },
          },
        });

        const publishedContentsByMsgId = new Map<string, string>();

        for await (const chunk of stream) {
          if (this.cancelledTasks.has(taskId)) {
            const cancelledUpdate: TaskStatusUpdateEvent = {
              kind: "status-update",
              taskId: taskId,
              contextId: contextId,
              status: {
                state: "canceled",
                timestamp: new Date().toISOString(),
              },
              final: true,
            };
            eventBus.publish(cancelledUpdate);
            return;
          }

          const allMessages: BaseMessage[] =
            (chunk as { messages: BaseMessage[] }).messages || [];
          const assistantMessages = allMessages.filter(
            (m): m is AIMessage => m._getType() === "ai",
          );

          const newAssistantMessages = assistantMessages.slice(
            initialAssistantCount,
          );

          // DEDUPLICATION: Track already-processed tool calls from the current graph execution.
          // We only want to skip tool calls that were already dispatched and handled in
          // *this same agent run* (i.e. tool calls in messages that came BEFORE our new input).
          // We use the pre-existing state messages so we don't accidentally skip tool calls
          // that legitimately need to re-run in a new user turn.
          const historyToolCalls = new Set<string>();
          const preExistingMessages = (stateValues?.messages ||
            []) as BaseMessage[];
          preExistingMessages.slice(0, initialAssistantCount).forEach(m => {
            if (AIMessage.isInstance(m)) {
              m.tool_calls?.forEach(tc => {
                if (tc.name)
                  historyToolCalls.add(`${tc.name}:${JSON.stringify(tc.args)}`);
              });
            }
          });

          for (const msg of newAssistantMessages) {
            const content = msg.content;
            let messageContent = "";
            if (typeof content === "string") {
              messageContent = content;
            } else if (Array.isArray(content)) {
              messageContent = content
                .map(c => {
                  if (typeof c === "string") return c;
                  if (c.type === "text") return c.text;
                  return "";
                })
                .join("");
            }

            if (messageContent) {
              const lastSent =
                publishedContentsByMsgId.get(msg.id || "default") || "";
              if (messageContent === lastSent) continue;
              publishedContentsByMsgId.set(msg.id || "default", messageContent);

              finalResponse = messageContent;

              const intermediateUpdate: TaskStatusUpdateEvent = {
                kind: "status-update",
                taskId: taskId,
                contextId: contextId,
                status: {
                  state: "working",
                  message: {
                    kind: "message",
                    role: "agent",
                    messageId: agentMessageId,
                    parts: [{ kind: "text", text: messageContent }],
                    taskId: taskId,
                    contextId: contextId,
                  },
                  timestamp: new Date().toISOString(),
                },
                final: false,
              };
              eventBus.publish(intermediateUpdate);
            }

            const toolCalls = msg.tool_calls || [];
            if (Array.isArray(toolCalls) && toolCalls.length > 0) {
              for (let toolCall of toolCalls) {
                if (toolCall.name === "intercept_client_call") {
                  toolCall = toolCall.args as typeof toolCall;
                }

                const isClientTool = clientToolNames.has(toolCall.name);

                const toolKey = `${toolCall.name}:${JSON.stringify(toolCall.args)}`;
                if (historyToolCalls.has(toolKey)) {
                  continue;
                }

                if (!detectedToolCalls.some(dt => dt.id === toolCall.id)) {
                  detectedToolCalls.push({
                    id: toolCall.id!,
                    name: toolCall.name,
                    args:
                      typeof toolCall.args === "string"
                        ? toolCall.args
                        : JSON.stringify(toolCall.args),
                  });
                }

                if (publishedToolCallIds.has(toolCall.id!)) continue;
                publishedToolCallIds.add(toolCall.id!);

                const toolCallUpdate: TaskStatusUpdateEvent = {
                  kind: "status-update",
                  taskId: taskId,
                  contextId: contextId,
                  status: {
                    state: "working",
                    message: {
                      kind: "message",
                      role: "agent",
                      messageId: agentMessageId,
                      parts: [
                        {
                          kind: "data",
                          data: {
                            type: "tool-call",
                            toolCallId: toolCall.id!,
                            toolName: toolCall.name,
                            args: toolCall.args,
                          },
                        } as DataPart,
                      ],
                      taskId: taskId,
                      contextId: contextId,
                    },
                    timestamp: new Date().toISOString(),
                  },
                  final: false,
                };
                eventBus.publish(toolCallUpdate);

                if (isClientTool) {
                  interruptedForToolCall = true;
                }
              }
            }
          }

          isInputRequired =
            "next" in chunk && (chunk as { next: string }).next !== "END";
        }
      } finally {
        // Cleanup
      }

      const agentMessageParts: Part[] = [];
      if (finalResponse) {
        agentMessageParts.push({ kind: "text", text: finalResponse });
      }

      for (const toolCall of detectedToolCalls) {
        if (
          !agentMessageParts.some(
            p =>
              p.kind === "data" &&
              (p as DataPart).data?.toolCallId === toolCall.id,
          )
        ) {
          agentMessageParts.push({
            kind: "data",
            data: {
              type: "tool-call",
              toolCallId: toolCall.id,
              toolName: toolCall.name,
              args: toolCall.args,
            },
          } as DataPart);
        }
      }

      if (agentMessageParts.length === 0) {
        if (interruptedForToolCall) {
          agentMessageParts.push({
            kind: "text",
            text: "Aguardando execução no navegador...",
          });
        } else {
          agentMessageParts.push({
            kind: "text",
            text: "Operação concluída sem retorno textual.",
          });
        }
      }

      const agentMessage: Message = {
        kind: "message",
        role: "agent",
        messageId: agentMessageId,
        parts: agentMessageParts,
        taskId: taskId,
        contextId: contextId,
      };
      messagesInContext.push(agentMessage);
      contexts.set(contextId, messagesInContext);

      const finalState =
        isInputRequired || interruptedForToolCall
          ? "input-required"
          : "completed";

      const finalUpdate: TaskStatusUpdateEvent = {
        kind: "status-update",
        taskId: taskId,
        contextId: contextId,
        status: {
          state: finalState,
          message: agentMessage,
          timestamp: new Date().toISOString(),
        },
        final: true,
      };
      eventBus.publish(finalUpdate);
    } catch (error: unknown) {
      const errorUpdate: TaskStatusUpdateEvent = {
        kind: "status-update",
        taskId: taskId,
        contextId: contextId,
        status: {
          state: "failed",
          message: {
            kind: "message",
            role: "agent",
            messageId: uuidv4(),
            parts: [
              {
                kind: "text",
                text: `Agent error: ${error instanceof Error ? error.message : String(error)}`,
              },
            ],
            taskId: taskId,
            contextId: contextId,
          },
          timestamp: new Date().toISOString(),
        },
        final: true,
      };
      eventBus.publish(errorUpdate);
    }
  }
}
