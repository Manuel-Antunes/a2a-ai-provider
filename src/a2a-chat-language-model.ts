import type {
  FilePart,
  Message,
  MessageSendParams,
  Part,
  SendMessageResponse,
  SendMessageSuccessResponse,
  Task,
  TaskArtifactUpdateEvent,
  TaskStatusUpdateEvent,
  TextPart,
} from "@a2a-js/sdk";
import { A2AClient } from "@a2a-js/sdk/client";
import {
  type LanguageModelV2,
  type LanguageModelV2CallOptions,
  type LanguageModelV2CallWarning,
  type LanguageModelV2Content,
  type LanguageModelV2File,
  type LanguageModelV2FilePart,
  type LanguageModelV2FinishReason,
  type LanguageModelV2Prompt,
  type LanguageModelV2StreamPart,
  type LanguageModelV2TextPart,
} from "@ai-sdk/provider";
import {
  convertAsyncIteratorToReadableStream,
  generateId,
  type IdGenerator,
} from "@ai-sdk/provider-utils";

type A2AStreamEventData =
  | Task
  | Message
  | TaskStatusUpdateEvent
  | TaskArtifactUpdateEvent;

export type A2aChatSettings = object;

export type A2aChatConfig = {
  readonly provider: string;
  readonly generateId?: IdGenerator;
  readonly executableTools?: Record<
    string,
    { execute: (args: unknown, options: unknown) => Promise<unknown> }
  >;
};

export function mapFinishReason(event: {
  status: { state: string };
}): LanguageModelV2FinishReason {
  if (event.status.state === "completed") {
    return "stop";
  }

  if (event.status.state === "input-required") {
    return "tool-calls";
  }

  if (event.status.state === "auth-required") {
    return "error";
  }

  if (event.status.state === "failed") {
    return "error";
  }

  if (event.status.state === "canceled") {
    return "other";
  }

  if (event.status.state === "rejected") {
    return "error";
  }

  if (event.status.state === "submitted") {
    return "stop";
  }

  if (event.status.state === "unknown") {
    return "unknown";
  }

  if (event.status.state === "working") {
    return "unknown";
  }

  return "unknown";
}

export function getResponseMetadata(event: A2AStreamEventData) {
  if (event.kind === "task") {
    return {
      id: event.id,
      modelId: undefined,
      timestamp: event.status.timestamp
        ? new Date(event.status.timestamp)
        : undefined,
    };
  }
  if (event.kind === "message") {
    return {
      id: event.messageId,
      modelId: undefined,
      timestamp: undefined,
    };
  }

  if (event.kind === "status-update") {
    return {
      id: event.taskId,
      modelId: undefined,
      timestamp: event.status.timestamp
        ? new Date(event.status.timestamp)
        : undefined,
    };
  }

  if (event.kind === "artifact-update") {
    return {
      id: event.taskId,
      modelId: undefined,
      timestamp: undefined,
    };
  }

  console.warn("Unknown event kind to get getResponseMetadata", event);

  return {};
}

function isErrorResponse(response: SendMessageResponse): boolean {
  return "error" in response;
}

export class A2aChatLanguageModel implements LanguageModelV2 {
  readonly specificationVersion = "v2";
  readonly provider: string;
  readonly modelId: string;
  readonly supportsToolCalls = true;
  readonly supportedUrls = {};
  private readonly config: A2aChatConfig;
  public static toolCallToTaskMap = new Map<string, string>();
  private static taskStates = new Map<
    string,
    {
      activeTextIds: Set<string>;
      finalizedTextIds: Set<string>;
      sentTextById: Map<string, string>;
      sentToolCallIds: Set<string>;
    }
  >();

  constructor(
    modelId: string,
    settings: A2aChatSettings,
    config: A2aChatConfig,
  ) {
    this.provider = config.provider;
    this.modelId = modelId;
    this.config = config;
    // Initialize with settings and config
  }

  async getClient(): Promise<A2AClient> {
    return A2AClient.fromCardUrl(this.modelId);
  }

  // Convert AI SDK prompt to provider format
  private getArgs(options: LanguageModelV2CallOptions) {
    const warnings: LanguageModelV2CallWarning[] = [];

    // Map messages to provider format
    const { messages, systemInstructions } = this.convertToProviderMessages(
      options.prompt,
    );

    const tools = options.tools?.map(tool => {
      if (tool.type === "function") {
        const functionTool = tool;
        return {
          type: "function",
          name: functionTool.name,
          description: functionTool.description,
          parameters: functionTool.inputSchema,
        };
      }
      return tool;
    });

    const body = {
      model: this.modelId,
      messages,
      systemInstructions,
      temperature: options.temperature,
      max_tokens: options.maxOutputTokens,
      stop: options.stopSequences,
      tools,
    };

    return { args: body, warnings };
  }

  private prepareMessage(
    options: LanguageModelV2CallOptions,
    args: ReturnType<typeof this.getArgs>["args"],
  ): Message {
    const message = args.messages[args.messages.length - 1];

    if (options.providerOptions?.a2a?.contextId) {
      message.contextId = options.providerOptions?.a2a?.contextId as string;
    }

    // Pass tools and instructions in metadata for backend consumption
    message.metadata = {
      ...(message.metadata || {}),
      tools: args.tools,
      instructions:
        [args.systemInstructions, options.providerOptions?.a2a?.instructions]
          .filter(Boolean)
          .join("\n") || undefined,
    };

    return message;
  }

  async doGenerate(
    options: Parameters<LanguageModelV2["doGenerate"]>[0],
  ): Promise<Awaited<ReturnType<LanguageModelV2["doGenerate"]>>> {
    const { args, warnings } = this.getArgs(options);

    const client = await A2AClient.fromCardUrl(this.modelId);
    if (args.messages.length < 1) {
      throw new Error("Cannot handle zero messages!");
    }

    const message = this.prepareMessage(options, args);

    const sendParams: MessageSendParams = {
      message,
      configuration: {
        blocking: true,
        acceptedOutputModes: ["text/plain", "task-status"],
      },
    };

    const sendResponse: SendMessageResponse =
      await client.sendMessage(sendParams);

    if (isErrorResponse(sendResponse)) {
      throw new Error(
        "Error sending message:" +
          (sendResponse as { error: { message: string } }).error.message,
      );
    }

    const response = (sendResponse as SendMessageSuccessResponse).result;

    const promptAssistantContents = new Set<string>();
    const promptToolCallIds = new Set<string>();

    options.prompt.forEach(m => {
      if (m.role === "assistant") {
        m.content.forEach(p => {
          if (p.type === "text") {
            promptAssistantContents.add(p.text.trim());
          } else if (p.type === "tool-call") {
            promptToolCallIds.add(p.toolCallId);
          }
        });
      }
    });

    const content: LanguageModelV2Content[] =
      this.convertProviderResponseToContent(response);

    const taskId = response.kind === "task" ? response.id : response.taskId;
    if (taskId) {
      content.forEach(part => {
        if (part.type === "tool-call") {
          A2aChatLanguageModel.toolCallToTaskMap.set(part.toolCallId, taskId);
        }
      });
    }

    return {
      content,
      finishReason:
        response.kind === "task"
          ? mapFinishReason(response)
          : content.some(p => p.type === "tool-call")
            ? "tool-calls"
            : "stop",
      usage: {
        inputTokens: 0,
        outputTokens: 0,
        totalTokens: 0,
      },
      request: { body: args },
      response: {
        id: response.kind === "task" ? response.id : response.messageId,
        body: response,
      },
      warnings,
    };
  }

  async doStream(
    options: Parameters<LanguageModelV2["doStream"]>[0],
  ): Promise<Awaited<ReturnType<LanguageModelV2["doStream"]>>> {
    const { args, warnings } = this.getArgs(options);
    const client = await A2AClient.fromCardUrl(this.modelId);
    if (args.messages.length < 1) {
      throw new Error("Cannot handle less then one message!");
    }

    const message = this.prepareMessage(options, args);

    const streamParams: MessageSendParams = {
      message,
    };

    const clientCard = await client.getAgentCard();
    const promptMessageIds = new Set<string>();
    const promptAssistantContents = new Set<string>();
    const promptToolCallIds = new Set<string>();
    for (const m of options.prompt) {
      const messageWithId = m as { id?: unknown };
      if (typeof messageWithId.id === "string") {
        promptMessageIds.add(messageWithId.id);
      }
      if (m.role === "assistant") {
        m.content.forEach(p => {
          if (p.type === "text") {
            promptAssistantContents.add(p.text.trim());
          } else if (p.type === "tool-call") {
            promptToolCallIds.add(p.toolCallId);
          }
        });
      }
    }

    let simulatedStream: ReadableStream<A2AStreamEventData> | null = null;

    if (!clientCard.capabilities.streaming) {
      const nonStreamingResponse = await client.sendMessage(streamParams);

      if ("result" in nonStreamingResponse) {
        simulatedStream = new ReadableStream<A2AStreamEventData>({
          start(controller) {
            controller.enqueue(nonStreamingResponse.result);
            controller.close();
          },
        });
      }

      if ("error" in nonStreamingResponse) {
        // Handle error
      }
    }

    const response = client.sendMessageStream(streamParams);
    let currentTaskId: string | undefined = message.taskId;
    let isFirstChunk = true;
    let activeTextIds = new Set<string>();
    let finalizedTextIds = new Set<string>();
    let sentTextById = new Map<string, string>();
    let sentToolCallIds = new Set<string>();
    let finishReason: LanguageModelV2FinishReason = "unknown";
    let streamStateIsSynced = false;

    const enqueueNonTextParts = (
      controller: TransformStreamDefaultController<LanguageModelV2StreamPart>,
      parts: Part[],
    ) => {
      const nonTextContentParts = parts.filter(part => part.kind !== "text");

      for (const part of nonTextContentParts) {
        if (part.kind === "file") {
          if ("bytes" in part.file) {
            controller.enqueue({
              type: "file",
              data: part.file.bytes,
              mediaType: part.file.mimeType as string,
            });
          }
        }

        if (part.kind === "data") {
          const data = part.data;
          if (data?.type === "tool-call") {
            const toolCallId = (data.toolCallId ||
              `tc-${generateId()}`) as string;
            if (currentTaskId) {
              A2aChatLanguageModel.toolCallToTaskMap.set(
                toolCallId,
                currentTaskId,
              );
            }

            if (sentToolCallIds.has(toolCallId) || promptToolCallIds.has(toolCallId)) {
              continue;
            }
            sentToolCallIds.add(toolCallId);

            const toolArgs = data.args
              ? typeof data.args === "string"
                ? data.args
                : JSON.stringify(data.args)
              : "{}";

            const toolCallChunk = {
              type: "tool-call" as const,
              toolCallId: toolCallId,
              toolName: data.toolName as string,
              input: toolArgs,
            };

            controller.enqueue(toolCallChunk);
            finishReason = "tool-calls";
          }
        }
      }
    };

    const enqueueTextParts = (
      controller: TransformStreamDefaultController<LanguageModelV2StreamPart>,
      parts: Part[],
      id: string,
      isFinal: boolean,
    ) => {
      const textContentParts = parts.filter(
        (part): part is TextPart => part.kind === "text",
      );

      if (textContentParts.length > 0) {
        const textContent = textContentParts.map(part => part.text).join(" ");

        const previouslySent = sentTextById.get(id) || "";

        if (!activeTextIds.has(id)) {
          if (finalizedTextIds.has(id) && textContent === previouslySent) {
            return;
          }
          controller.enqueue({ type: "text-start", id });
          activeTextIds.add(id);
        }

        if (textContent !== previouslySent) {
          const currentPreviouslySent = sentTextById.get(id) || "";
          let delta = "";
          if (textContent.startsWith(currentPreviouslySent)) {
            delta = textContent.slice(currentPreviouslySent.length);
          } else if (currentPreviouslySent.startsWith(textContent)) {
            return;
          } else {
            delta = textContent;
          }

          if (delta.length > 0) {
            controller.enqueue({
              type: "text-delta",
              id: id as string,
              delta,
            });
            sentTextById.set(id as string, textContent);
          }
        }

        if (isFinal) {
          controller.enqueue({
            type: "text-end",
            id,
          });
          activeTextIds.delete(id);
          finalizedTextIds.add(id);
        }
      }
    };

    const enqueueParts = (
      controller: TransformStreamDefaultController<LanguageModelV2StreamPart>,
      parts: Part[],
      id: string,
      isFinal: boolean,
    ) => {
      if (promptMessageIds.has(id)) {
        return;
      }
      enqueueNonTextParts(controller, parts);
      enqueueTextParts(controller, parts, id, isFinal);
    };

    return {
      stream: (
        simulatedStream || convertAsyncIteratorToReadableStream(response)
      ).pipeThrough(
        new TransformStream<A2AStreamEventData, LanguageModelV2StreamPart>({
          start(controller) {
            controller.enqueue({ type: "stream-start", warnings });
          },

          transform(event, controller) {
            if (options.includeRawChunks) {
              controller.enqueue({ type: "raw", rawValue: event });
            }

            if (isFirstChunk) {
              isFirstChunk = false;

              controller.enqueue({
                type: "response-metadata",
                ...getResponseMetadata(event),
              });
            }

            if (event.kind === "status-update") {
              if (event.taskId) currentTaskId = event.taskId;

              if (event.status.message && event.status.message.parts) {
                enqueueParts(
                  controller,
                  event.status.message.parts,
                  event.status.message.messageId,
                  !!event.final,
                );
              }

              if (event.final) {
                finishReason = mapFinishReason(event);
              }
            } else if (event.kind === "artifact-update") {
              event.artifact.parts.forEach(() => {
                // Process parts
              });

              enqueueParts(
                controller,
                event.artifact.parts,
                event.artifact.artifactId,
                event.lastChunk as boolean,
              );
            } else {
              if (event.kind === "task") {
                if (event.id) currentTaskId = event.id;
              }

              if (isFirstChunk) {
                isFirstChunk = false;
                controller.enqueue({
                  type: "response-metadata",
                  ...getResponseMetadata(event),
                });
              }

              if (currentTaskId && !streamStateIsSynced) {
                const globalState =
                  A2aChatLanguageModel.taskStates.get(currentTaskId);
                if (globalState) {
                  activeTextIds.forEach(id =>
                    globalState.activeTextIds.add(id),
                  );
                  sentTextById.forEach((v, k) =>
                    globalState.sentTextById.set(k, v),
                  );
                  sentToolCallIds.forEach(id =>
                    globalState.sentToolCallIds.add(id),
                  );
                  finalizedTextIds.forEach(id =>
                    globalState.finalizedTextIds.add(id),
                  );

                  activeTextIds = globalState.activeTextIds;
                  sentTextById = globalState.sentTextById;
                  sentToolCallIds = globalState.sentToolCallIds;
                  finalizedTextIds = globalState.finalizedTextIds;
                  streamStateIsSynced = true;
                } else {
                  A2aChatLanguageModel.taskStates.set(currentTaskId, {
                    activeTextIds,
                    finalizedTextIds,
                    sentTextById,
                    sentToolCallIds,
                  });
                  streamStateIsSynced = true;
                }
              }

              if (event.kind === "task" && event.status.message) {
                enqueueParts(
                  controller,
                  event.status.message.parts,
                  event.status.message.messageId,
                  false,
                );
              }
              if (event.kind === "task" && event.artifacts) {
                for (const artifact of event.artifacts) {
                  enqueueParts(
                    controller,
                    artifact.parts,
                    artifact.artifactId,
                    true,
                  );
                }
              }

              if (event.kind === "message") {
                enqueueParts(controller, event.parts, event.messageId, true);
              }

              if (event.kind === "task") {
                const taskFinishReason = mapFinishReason(
                  event as unknown as TaskStatusUpdateEvent,
                );
                if (taskFinishReason !== "unknown") {
                  finishReason = taskFinishReason;
                }
              }

              if (finishReason === "unknown") {
                finishReason = "stop";
              }
            }
          },

          flush(controller) {
            activeTextIds.forEach(activeTextId => {
              controller.enqueue({ type: "text-end", id: activeTextId });
            });

            controller.enqueue({
              type: "finish",
              finishReason,
              usage: {
                inputTokens: Number.NaN,
                outputTokens: Number.NaN,
                totalTokens: Number.NaN,
              },
            });
          },
        }),
      ),
    };
  }

  private convertToProviderMessages(prompt: LanguageModelV2Prompt): {
    messages: Message[];
    systemInstructions?: string;
  } {
    let systemInstructions: string | undefined;

    const messages = prompt
      .filter(message => {
        if (message.role === "system") {
          if (typeof message.content === "string") {
            systemInstructions =
              (systemInstructions ? systemInstructions + "\n" : "") +
              message.content;
          }
          return false;
        }
        return (
          message.role === "assistant" ||
          message.role === "user" ||
          message.role === "tool"
        );
      })
      .map(message => {
        const role = message.role === "assistant" ? "agent" : "user";
        const parts: Part[] = [];

        if (typeof message.content === "string") {
          parts.push({ kind: "text", text: message.content });
        } else if (Array.isArray(message.content)) {
          for (const part of message.content) {
            if (part.type === "text") {
              parts.push({ kind: "text", text: part.text });
            } else if (part.type === "file") {
              parts.push(this.convertFileToProviderPart(part));
            } else if (part.type === "tool-call") {
              parts.push({
                kind: "data",
                data: {
                  type: "tool-call",
                  toolCallId: part.toolCallId,
                  toolName: part.toolName,
                  args: part.input,
                },
              });
            } else if (part.type === "tool-result") {
              let resultValue: unknown = "";

              if (part.output.type === "text" || part.output.type === "json") {
                resultValue = part.output.value;
              } else if (part.output.type === "error-text" || part.output.type === "error-json") {
                const errorValue = part.output.value as { message?: string } | null | undefined;
                resultValue = `Error executing tool: ${
                  errorValue?.message || part.output.value || "Unknown error"
                }`;
              }

              parts.push({
                kind: "data",
                data: {
                  type: "tool-result",
                  toolCallId: part.toolCallId,
                  toolName: part.toolName,
                  result: typeof resultValue === "string"
                      ? resultValue
                      : JSON.stringify(resultValue),
                },
              });
            }
          }
        }

        const providerMessage = {
          role,
          kind: "message" as const,
          messageId:
            "id" in message && typeof message.id === "string"
              ? message.id
              : generateId(),
          parts,
        } as Message;

        if (role === "user") {
          for (const p of parts) {
            if (p.kind === "data" && p.data?.type === "tool-result") {
              const toolCallId = p.data?.toolCallId as string;
              if (toolCallId) {
                const taskId =
                  A2aChatLanguageModel.toolCallToTaskMap.get(toolCallId);
                if (taskId) {
                  providerMessage.taskId = taskId;
                  break;
                }
              }
            }
          }
        }

        return providerMessage;
      }) as Message[];

    return { messages, systemInstructions };
  }

  private convertProviderPartToContent(part: Part): LanguageModelV2Content[] {
    const content: LanguageModelV2Content[] = [];

    if (part.kind === "text") {
      content.push({
        type: "text",
        text: part.text,
      } as LanguageModelV2TextPart);
    }

    if (part.kind === "file") {
      if ("bytes" in part.file) {
        const binaryString = atob(part.file.bytes as string);
        const bytes = new Uint8Array(binaryString.length);
        for (let i = 0; i < binaryString.length; i++) {
          bytes[i] = binaryString.charCodeAt(i);
        }

        content.push({
          type: "file",
          mediaType: part.file.mimeType as string,
          data: bytes,
        } as LanguageModelV2File);
      } else {
        if ("uri" in part.file) {
          content.push({
            type: "file",
            mediaType: part.file.mimeType as string,
            data: part.file.uri as string,
          } as LanguageModelV2File);
        }
      }
    }
    if (part.kind === "data") {
      const data = part.data;
      if (data?.type === "tool-call") {
        content.push({
          type: "tool-call",
          toolCallId: data.toolCallId as string,
          toolName: data.toolName as string,
          input:
            typeof data.args === "string"
              ? data.args
              : JSON.stringify(data.args),
        });
      }
      if (data?.type === "tool-result") {
        content.push({
          type: "tool-result",
          toolCallId: data.toolCallId as string,
          toolName: data.toolName as string,
          result: data.result,
        });
      }
    }

    return content;
  }

  private convertProviderResponseToContent(
    response: Task | Message,
  ): LanguageModelV2Content[] {
    let content: LanguageModelV2Content[] = [];

    if (response.kind === "message") {
      response.parts.forEach(part => {
        content = content.concat(
          ...this.convertProviderPartToContent(part).flat(),
        );
      });
    }

    if (response.kind === "task") {
      if (response.status.message) {
        response.status.message.parts.forEach(part => {
          content = content.concat(
            ...this.convertProviderPartToContent(part).flat(),
          );
        });
      }
      response.artifacts?.forEach(artifact => {
        artifact.parts.forEach(part => {
          content = content.concat(
            ...this.convertProviderPartToContent(part).flat(),
          );
        });
      });
    }

    return content;
  }

  private convertFileToProviderPart(part: LanguageModelV2FilePart): FilePart {
    if (part.data instanceof URL) {
      return {
        kind: "file",
        file: {
          mimeType: part.mediaType,
          name: part.filename,
          uri: part.data.toString(),
        },
      };
    }

    let bytes: string;
    if (typeof part.data === "string") {
      // Check if it's a data URL — extract the base64 portion
      if (part.data.startsWith("data:")) {
        const commaIndex = part.data.indexOf(",");
        bytes = commaIndex >= 0 ? part.data.slice(commaIndex + 1) : part.data;
      } else {
        bytes = part.data;
      }
    } else {
      const data = part.data;
      const uint8 = data instanceof Uint8Array ? data : new Uint8Array(data);

      // Use loop-based conversion to avoid stack overflow with large files
      let binary = "";
      const len = uint8.byteLength;
      for (let i = 0; i < len; i++) {
        binary += String.fromCharCode(uint8[i]);
      }
      bytes = btoa(binary);
    }

    return {
      kind: "file",
      file: {
        mimeType: part.mediaType,
        name: part.filename,
        bytes,
      },
    };
  }
}
