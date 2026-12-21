import { describe, expect, test, vi, afterEach } from "vitest";
import type { GenerateContentRequest } from "@google/generative-ai";
import { HumanMessage, SystemMessage } from "@langchain/core/messages";
import { ChatGoogleGenerativeAI } from "../chat_models.js";

type TestGoogleGenAIClient = {
  systemInstruction?: unknown;
  generateContentStream: (
    request: GenerateContentRequest,
    options?: unknown
  ) => Promise<{ stream: AsyncIterable<Record<string, unknown>> }>;
};

function getTestClient(model: ChatGoogleGenerativeAI): TestGoogleGenAIClient {
  return (model as unknown as { client: TestGoogleGenAIClient }).client;
}

function geminiTextStream() {
  return (async function* () {
    yield {
      candidates: [{ content: { parts: [{ text: "Hello" }] } }],
    };
    yield {
      candidates: [{ content: { parts: [{ text: " world" }] } }],
    };
  })();
}

function geminiReasoningStream() {
  return (async function* () {
    yield {
      candidates: [
        {
          content: {
            parts: [{ text: "Let me reason...", thought: true }],
          },
        },
      ],
    };
  })();
}

function geminiToolStream() {
  return (async function* () {
    yield {
      candidates: [
        {
          content: {
            parts: [{ text: "Let me search." }],
          },
        },
      ],
    };
    yield {
      candidates: [
        {
          content: {
            parts: [
              {
                functionCall: {
                  name: "web_search",
                  args: { query: "weather" },
                },
              },
            ],
          },
        },
      ],
    };
  })();
}

function geminiUsageStream() {
  return (async function* () {
    yield {
      usageMetadata: {
        promptTokenCount: 10,
        candidatesTokenCount: 4,
        totalTokenCount: 14,
      },
      candidates: [{ content: { parts: [{ text: "Hi" }] } }],
    };
  })();
}

function mockGoogleGenAI(
  stream: AsyncIterable<Record<string, unknown>>,
  modelName = "gemini-2.0-flash"
) {
  const model = new ChatGoogleGenerativeAI({
    apiKey: "fake-key",
    model: modelName,
  });
  vi.spyOn(getTestClient(model), "generateContentStream").mockResolvedValue({
    stream,
  });
  return model;
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("streaming usage metadata", () => {
  test("reports cache_read deltas on individual preview chunks", async () => {
    async function* stream() {
      for (const count of [218_000, 219_000, 219_000]) {
        yield {
          candidates: [{ content: { parts: [{ text: "part" }] } }],
          usageMetadata: {
            promptTokenCount: 220_000,
            cachedContentTokenCount: count,
          },
        };
      }
    }

    const model = mockGoogleGenAI(stream(), "gemini-3-pro-preview");
    const details = [];
    for await (const chunk of await model.stream("Hello")) {
      details.push(chunk.usage_metadata?.input_token_details);
    }
    // Only cache_read is asserted: the over_200k fields are fixed separately in #12353.
    expect(details.map((d) => d?.cache_read)).toEqual([218_000, 1_000, 0]);
  });

  test.each([false, true])(
    "counts cumulative usage once (missing middle usage %s)",
    async (skipMiddle) => {
      const prompt = 20_000;
      const cached = 18_000;
      async function* stream() {
        for (const count of [5, 10, 15]) {
          const candidates = [{ content: { parts: [{ text: "part" }] } }];
          if (skipMiddle && count === 10) {
            yield { candidates };
          } else {
            yield {
              candidates,
              usageMetadata: {
                promptTokenCount: prompt,
                cachedContentTokenCount: cached,
                candidatesTokenCount: count,
                totalTokenCount: prompt + count,
              },
            };
          }
        }
      }

      const model = mockGoogleGenAI(stream());
      model.streaming = true;
      const reply = await model.invoke("Hello");
      expect(reply.usage_metadata).toMatchObject({
        input_tokens: prompt,
        output_tokens: 15,
        total_tokens: prompt + 15,
        input_token_details: {
          cache_read: cached,
        },
      });
    }
  );
});

describe("ChatGoogleGenerativeAI.streamEvents", () => {
  test("streams text", async () => {
    await expect(
      mockGoogleGenAI(geminiTextStream()).streamEvents("Hello")
    ).toHaveStreamText("Hello world");
  });

  test("streams reasoning", async () => {
    await expect(
      mockGoogleGenAI(geminiReasoningStream()).streamEvents("Hello")
    ).toHaveStreamReasoning("Let me reason...");
  });

  test("streams tool calls", async () => {
    await expect(
      mockGoogleGenAI(geminiToolStream()).streamEvents("Hello")
    ).toHaveStreamToolCalls([
      { name: "web_search", args: { query: "weather" } },
    ]);
  });

  test("streams usage", async () => {
    await expect(
      mockGoogleGenAI(geminiUsageStream()).streamEvents("Hello")
    ).toHaveStreamUsage({
      input_tokens: 10,
      output_tokens: 4,
      total_tokens: 14,
    });
  });

  test("passes system instructions per streamEvents request", async () => {
    const model = new ChatGoogleGenerativeAI({
      apiKey: "fake-key",
      model: "gemini-2.0-flash",
    });
    const generateContentStream = vi
      .spyOn(getTestClient(model), "generateContentStream")
      .mockResolvedValue({
        stream: geminiTextStream(),
      });

    await expect(
      model.streamEvents([
        new SystemMessage("StreamV2 system instruction"),
        new HumanMessage("Hello"),
      ])
    ).toHaveStreamText("Hello world");

    const [[request]] = generateContentStream.mock.calls;
    expect(request.systemInstruction).toEqual({
      role: "system",
      parts: [{ text: "StreamV2 system instruction" }],
    });
    expect(request.contents).toEqual([
      { role: "user", parts: [{ text: "Hello" }] },
    ]);
    expect(getTestClient(model).systemInstruction).toBeUndefined();
  });

  test("passes system instructions per stream request", async () => {
    const model = new ChatGoogleGenerativeAI({
      apiKey: "fake-key",
      model: "gemini-2.0-flash",
    });
    const generateContentStream = vi
      .spyOn(getTestClient(model), "generateContentStream")
      .mockResolvedValue({
        stream: geminiTextStream(),
      });

    const stream = await model.stream([
      new SystemMessage("Stream system instruction"),
      new HumanMessage("Hello"),
    ]);
    const chunks = [];
    for await (const chunk of stream) {
      chunks.push(chunk.text);
    }

    const [[request]] = generateContentStream.mock.calls;
    expect(chunks.join("")).toBe("Hello world");
    expect(request.systemInstruction).toEqual({
      role: "system",
      parts: [{ text: "Stream system instruction" }],
    });
    expect(request.contents).toEqual([
      { role: "user", parts: [{ text: "Hello" }] },
    ]);
    expect(getTestClient(model).systemInstruction).toBeUndefined();
  });
});
