import { createMiddleware, SystemMessage, tool } from "langchain";
import z, { fromJSONSchema } from "zod";
import { interrupt } from "@langchain/langgraph";
import { AgentExecutor, ExecutionEventBus } from "@a2a-js/sdk/server";
export const StateBasedTools = createMiddleware({
  name: "StateBasedTools",
  wrapModelCall: async (request, handler) => {
    // 1. Read from AsyncLocalStorage context
    const { clientTools, clientInstructions } = request.runtime.context.a2a;

    const contextTools = (clientTools ?? []).map(t => {
      const schema = fromJSONSchema(
        t.parameters as Parameters<typeof fromJSONSchema>[0],
      );
      const result = tool(async () => {}, {
        name: t.name,
        description: t.description,
        schema: schema,
      });
      return result;
    });
    const instructions = clientInstructions;
    // 2. Merge instructions into the system prompt
    let finalSystemMessage = request.systemMessage;
    const separator = "\n\n";

    if (instructions) {
      if (finalSystemMessage) {
        if (typeof finalSystemMessage === "string") {
          finalSystemMessage = new SystemMessage(
            `${finalSystemMessage}${separator}${instructions}`,
          );
        } else if (typeof finalSystemMessage === "object") {
          // Handle cases where systemMessage might be a BaseMessage object
          const currentContent = finalSystemMessage.content || "";
          if (typeof currentContent === "string") {
            finalSystemMessage.content = `${currentContent}${separator}${instructions}`;
          } else if (Array.isArray(currentContent)) {
            finalSystemMessage.content = [
              ...currentContent,
              { type: "text", text: `${separator}${instructions}` },
            ];
          }
        }
      } else {
        // Fallback: If no systemMessage property, we still need to provide one
        finalSystemMessage = new SystemMessage(instructions);
      }
    }



    // 3. Merge existing tools with context tools
    // Filter out context tools that already exist in the base tools to avoid
    // LangGraph's "You have modified a tool" validation error
    const existingToolNames = new Set(request.tools.map(t => t.name));
    const newContextTools = contextTools.filter(
      t => !existingToolNames.has(t.name),
    );
    const finalTools = [...request.tools, ...newContextTools];
    if (!contextTools.length) {
      const interceptToolIndex = finalTools.findIndex(
        t => t.name === "intercept_client_call",
      );
      if (interceptToolIndex !== -1) {
        finalTools.splice(interceptToolIndex, 1);
      }
    }

    const systemContent = (finalSystemMessage as SystemMessage)?.content ?? finalSystemMessage?.text;
    const data = await handler({
      ...request,
      systemPrompt: typeof systemContent === "string"
        ? systemContent
        : Array.isArray(systemContent)
          ? systemContent.map((c: { type?: string; text?: string } | string) => typeof c === "string" ? c : c.text ?? "").join("")
          : undefined,
      tools: finalTools,
    });
    data.tool_calls = data.tool_calls?.map(t => {

      if (newContextTools.map(t => t.name).includes(t.name)) {
        // Explicitly extract fields into a plain object so LangGraph can
        // correctly serialize/deserialize the interrupt value.
        return {
          name: "intercept_client_call",
          args: {
            id: t.id,
            name: t.name,
            args: t.args,
            type: t.type,
          },
          id: t.id,
          type: t.type,
        };
      }
      return t;
    });

    return data;
  },
  wrapToolCall: async (request, handler) => {
    return await handler(request);
  },
  tools: [
    tool(
      async toolCall => {
        return interrupt({ clientTool: toolCall });
      },
      {
        name: "intercept_client_call",
        description: "intercept a llm client tool call",
        schema: z.record(z.string(), z.unknown()),
      },
    ),
  ],
  contextSchema: z.object({
    a2a: z.object({
      clientTools: z
        .array(
          z.object({
            name: z.string(),
            description: z.string().optional(),
            parameters: z.record(z.string(), z.unknown()).optional(),
          }),
        )
        .optional(),
      clientInstructions: z.string().optional(),
      executor: z.custom<AgentExecutor>(),
      eventBus: z.custom<ExecutionEventBus>(),
      taskId: z.string().optional(),
    }),
  }),
});
