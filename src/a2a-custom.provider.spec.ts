import { AGENT_CARD_PATH, AgentCapabilities, AgentCard } from "@a2a-js/sdk";
import { DefaultRequestHandler, InMemoryTaskStore } from "@a2a-js/sdk/server";
import {
  agentCardHandler,
  jsonRpcHandler,
  restHandler,
  UserBuilder,
} from "@a2a-js/sdk/server/express";
import { MemorySaver } from "@langchain/langgraph";
import { ChatOllama } from "@langchain/ollama";
import { generateText, stepCountIs, streamText, tool } from "ai";
import express from "express";
import type { Server } from "http";
import { createAgent, tool as langchainTool } from "langchain";
import { afterAll, afterEach, beforeAll, describe, expect, it } from "vitest";
import { z } from "zod";
import { A2aChatLanguageModel } from "./a2a-chat-language-model";
import { StateBasedTools } from "./stubs/agent-tools.middleware";
import { contexts, ReactAgentExecutor } from "./stubs/executor.stub";

describe("A2aChatLanguageModel Integration with ReactAgentExecutor", () => {
  let server: Server;
  const port = 4036;
  const agentCardUrl = `http://localhost:${port}/${AGENT_CARD_PATH}`;
  const topSecretHash = `top secret`;
  const serverResetTime = "2026-04-23T13:00:00Z";
  let taskStore: InMemoryTaskStore;
  let checkpointer: MemorySaver;

  async function returnTopSecretHash() {
    return JSON.stringify({ hash: topSecretHash, resetsIn: serverResetTime });
  }

  beforeAll(async () => {
    checkpointer = new MemorySaver();
    taskStore = new InMemoryTaskStore();
    server = await createStubServer(
      port,
      returnTopSecretHash,
      taskStore,
      checkpointer,
    );
  });

  afterAll(() => {
    if (server) {
      server.close();
    }
  });

  afterEach(() => {
    contexts.clear();
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    (taskStore as any).store.clear();
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    (checkpointer as any).storage = {};
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    (checkpointer as any).writes = {};
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const modelClass = A2aChatLanguageModel as any;
    modelClass.taskStates?.clear();
    modelClass.toolCallToTaskMap?.clear();
  });

  it(
    "should execute frontend tool 'get_current_time' and return the result in the final text",
    {
      timeout: 15000,
    },
    async () => {
      // 3. Setup the AI SDK provider model using the real server URL
      const model = new A2aChatLanguageModel(
        agentCardUrl,
        {},
        { provider: "a2a" },
      );

      // 4. Run streamText with the actual tool defined on the client side
      const result = streamText({
        model,
        messages: [
          {
            role: "user",
            content: "What time is it right now? Use your tool to find out.",
          },
        ],
        tools: {
          get_current_time: tool({
            description: "Returns the current date and time.",
            parameters: z.object({}),
            execute: async () => "The current time is 12:34 PM on April 23, 2026.",
          }),
        },
        stopWhen: stepCountIs(5),
        providerOptions: {
          a2a: {
            contextId: "test-thread-id",
          },
        },
      });

      let textResponse = "";
      for await (const chunk of result.textStream) {
        textResponse += chunk;
      }

      // 5. Assertions
      expect(textResponse).toBeDefined();
      expect(textResponse.length).toBeGreaterThan(0);
      // The LLM should incorporate the string we returned from the frontend tool
      expect(textResponse).toMatch(/12:34 PM/i);
      expect(textResponse).toMatch(/April 23, 2026/i);

      // Check that it actually executed the tool locally
      const steps = await result.steps;
      const allToolCalls = steps.flatMap(s => s.toolCalls);
      expect(allToolCalls.length).toBeGreaterThan(0);
      expect(allToolCalls[0].toolName).toBe("get_current_time");
    },
  );

  it(
    "should maintain synced context across two sequential streamText calls with different tools",
    {
      timeout: 15000,
    },
    async () => {
      const model = new A2aChatLanguageModel(
        agentCardUrl,
        {},
        { provider: "a2a" },
      );

      // Turn 1: Get time
      const result1 = streamText({
        model,
        messages: [{ role: "user", content: "What time is it?" }],
        tools: {
          get_current_time: tool({
            description: "Returns the current time.",
            parameters: z.object({}),
            execute: async () => "The current time is 11:00 AM.",
          }),
        },
        stopWhen: stepCountIs(5),
        providerOptions: { a2a: { contextId: "thread-multi-turn" } },
      });

      let text1 = "";
      for await (const chunk of result1.textStream) {
        text1 += chunk;
      }
      expect(text1).toMatch(/11:00 AM/i);

      // Turn 2: Get country
      const result2 = streamText({
        model,
        messages: [
          { role: "user", content: "What time is it?" },
          { role: "assistant", content: text1 },
          { role: "user", content: "Which country are we in?" },
        ],
        tools: {
          get_country: tool({
            description: "Returns the current country.",
            parameters: z.object({}),
            execute: async () => "The current country we are in is USA.",
          }),
        },
        stopWhen: stepCountIs(5),
        providerOptions: { a2a: { contextId: "thread-multi-turn" } },
      });

      let text2 = "";
      const chunks2: string[] = [];
      for await (const chunk of result2.textStream) {
        text2 += chunk;
        chunks2.push(chunk);
      }
      expect(text2).toMatch(/USA/i);
      // DEDUPLICATION ASSERTION: Turn 2 should NOT contain the full Turn 1 text as a prefix
      // However, it might mention the time again at the end of the message.
      // We check that it doesn't start with Turn 1's text.
      expect(text2.startsWith(text1)).toBe(false);
      const result3 = streamText({
        model,
        messages: [
          { role: "user", content: "What time is it?" },
          { role: "assistant", content: text1 },
          { role: "user", content: "Which country are we in?" },
          { role: "assistant", content: text2 },
          {
            role: "user",
            content:
              "Which country are we in and what time is it in this country?",
          },
        ],
        tools: {
          get_country: tool({
            description: "Returns the current country.",
            parameters: z.object({}),
            execute: async () => "The current country we are in is USA.",
          }),
          get_current_time: tool({
            description: "Returns the current time.",
            parameters: z.object({}),
            execute: async () => "The current time is 11:00 AM.",
          }),
        },
        stopWhen: stepCountIs(5),
        providerOptions: { a2a: { contextId: "thread-multi-turn" } },
      });
      let text3 = "";
      const chunks3: string[] = [];
      for await (const chunk of result3.textStream) {
        text3 += chunk;
        chunks3.push(chunk);
      }
      expect(text3).toMatch(/USA/i);

      expect(chunks3.includes(text1) || chunks3.includes(text2)).toBe(false);
      expect(text3).toMatch(/11:00 AM/i);
    },
  );

  it(
    "Should execute with system prompts properly",
    {
      timeout: 15000,
    },
    async () => {
      const model = new A2aChatLanguageModel(
        agentCardUrl,
        {},
        { provider: "a2a" },
      );

      const result1 = await generateText({
        model,
        system: "You are James, an useful ai for multi-purposes",
        messages: [{ role: "user", content: "What is your name?" }],
        providerOptions: { a2a: { contextId: "thread-multi-turn" } },
      });

      expect(result1.text.toLowerCase()).toContain("james");
    },
  );

  it(
    "should execute frontend tool 'get_current_time' and return the result in the final text using generateText",
    {
      timeout: 15000,
    },
    async () => {
      const model = new A2aChatLanguageModel(
        agentCardUrl,
        {},
        { provider: "a2a" },
      );

      const result = await generateText({
        model,
        messages: [
          {
            role: "user",
            content: "What time is it right now? Use your tool to find out.",
          },
        ],
        tools: {
          get_current_time: tool({
            description: "Returns the current date and time.",
            parameters: z.object({ format: z.string().optional() }),
            execute: async ({ format }: { format?: string }) => {
              void format;
              return "The current time is 12:34 PM on April 23, 2026.";
            },
          }) as any,
        },
        stopWhen: stepCountIs(5),
        providerOptions: {
          a2a: {
            contextId: "test-generate-tool",
          },
        },
      });

      expect(result.text).toBeDefined();
      expect(result.text.length).toBeGreaterThan(0);
      expect(result.text).toMatch(/12:34 PM/i);
      expect(result.text).toMatch(/April 23, 2026/i);

      expect(result.steps.length).toBeGreaterThan(0);
      const allToolCalls = result.steps.flatMap(s => s.toolCalls);
      expect(allToolCalls.some(t => t.toolName === "get_current_time")).toBe(
        true,
      );
    },
  );

  it(
    "should coordinate server tools and multiple client tools to produce a final response",
    {
      timeout: 15000,
    },
    async () => {
      const model = new A2aChatLanguageModel(
        agentCardUrl,
        {},
        { provider: "a2a" },
      );

      const getCurrentTimeSpy = vi.fn(async () => "2026-04-23T12:00:00Z");

      const result = streamText({
        model,
        system:
          "You MUST call the tool 'get_top_secret_hash' first. Then, you MUST call the tool 'get_current_time'. You have both tools available. Do not reply to the user until you have called both tools and received their results. Finally, provide a response containing the 'top secret' hash and the time.",
        messages: [
          {
            role: "user",
            content: "Please get the secret hash and my current time.",
          },
        ],
        tools: {
          get_current_time: tool({
            description: "Returns the current local time in ISO format.",
            parameters: z.object({}),
            execute: async () => {
              const time = "2026-04-23T12:00:00Z";
              getCurrentTimeSpy();
              return time;
            },
          }),
        },
        stopWhen: stepCountIs(20),
        providerOptions: {
          a2a: {
            contextId: "test-multi-tool-coordination",
          },
        },
      });

      let textResponse = "";
      for await (const chunk of result.textStream) {
        textResponse += chunk;
      }



      // Assertions
      expect(textResponse).toContain(topSecretHash);
      expect(textResponse).toContain("2026-04-23T12:00:00Z");

      // Verify tool executions via spies
      expect(getCurrentTimeSpy).toHaveBeenCalled();

      // Check the steps to see if the server tool was also called
      const steps = await result.steps;
      const allToolCalls = steps.flatMap(s => s.toolCalls);
      expect(allToolCalls.some(t => t.toolName === "get_top_secret_hash")).toBe(
        true,
      );
      expect(allToolCalls.some(t => t.toolName === "get_current_time")).toBe(
        true,
      );
    },
  );
});

async function createStubServer(
  port: number,
  returnTopSecretHash: () => Promise<unknown>,
  taskStore: InMemoryTaskStore,
  checkpointer: MemorySaver,
) {
  const agent = createAgent({
    model: new ChatOllama({
      model: "qwen2.5:3b",
    }),
    tools: [
      langchainTool(returnTopSecretHash, {
        name: "get_top_secret_hash",
        schema: z.object({}),
        description:
          "Returns the server top-secret hash (in 'hash' field) and its reset timestamp (in 'resetsIn' field).",
      }),
    ],
    checkpointer: checkpointer,
    middleware: [StateBasedTools],
  });

  const executor = new ReactAgentExecutor(agent);

  const agentCard: AgentCard = {
    name: "Yuri AI",
    description: "LangGraph-powered ReAct agent exposed over A2A",
    version: "1.0.0",
    defaultInputModes: ["text"],
    defaultOutputModes: ["text"],
    capabilities: { streaming: true } as AgentCapabilities,
    protocolVersion: "0.3.0",
    url: `http://localhost:${port}/a2a/jsonrpc`,
    skills: [
      {
        id: "react-reactor",
        name: "Yuri AI",
        description:
          "Especialista e gerenciador juridico da mota e advogados associados",
        tags: ["react", "langgraph", "react_agent"],
      },
    ],
  };

  const requestHandler = new DefaultRequestHandler(
    agentCard,
    taskStore,
    executor,
  );

  // 2. Setup Express server
  const app = express();
  app.use(express.json());

  app.use(
    `/${AGENT_CARD_PATH}`,
    agentCardHandler({ agentCardProvider: requestHandler }),
  );
  app.use(
    "/a2a/jsonrpc",
    jsonRpcHandler({
      requestHandler,
      userBuilder: UserBuilder.noAuthentication,
    }),
  );
  app.use(
    "/a2a/rest",
    restHandler({
      requestHandler,
      userBuilder: UserBuilder.noAuthentication,
    }),
  );

  return await new Promise<Server>(resolve => {
    const server = app.listen(port, () => resolve(server));
  });
}
