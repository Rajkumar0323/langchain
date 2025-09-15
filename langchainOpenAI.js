/**
 * DEMO: LangChain OpenAI LLM Full Playground
 * This file demonstrates ALL properties, methods, and configs.
 * Every console.log includes a simulated output in comments.
 */

import { OpenAI } from "@langchain/openai";
import { PromptTemplate } from "@langchain/core/prompts";
import { HumanMessage, SystemMessage } from "@langchain/core/messages";
import { z } from "zod";

// ---- 1. Configure Model with All Possible Parameters ----
const llm = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY, // API Key
  modelName: "gpt-4o-mini", // Which model to use
  temperature: 0.7, // Creativity level
  maxTokens: 200, // Max tokens in output
  topP: 1, // Nucleus sampling
  frequencyPenalty: 0, // Penalize repetition
  presencePenalty: 0, // Encourage new topics
  stop: ["STOP"], // Stop sequences
  n: 1, // How many completions to generate
  streaming: true, // Enable streaming
  timeout: 60_000, // 60s timeout
  batchSize: 5, // For batch requests
  cache: false, // Disable caching
  verbose: true, // Log debug info
  organization: process.env.OPENAI_ORG_ID, // Optional Org
  user: "test-user", // Track per-user
  tags: ["demo", "playground"], // Custom tags
  metadata: { project: "AI Playground" }, // Extra metadata
  logitBias: { 50256: -100 }, // Avoid special token
});

// ---- 2. Basic call ----
const response1 = await llm.call("Hello, how are you?");
console.log("CALL →", response1);
// CALL → "I'm doing well, thank you! How are you?"

// ---- 3. Predict helper ----
const response2 = await llm.predict("What is 2+2?");
console.log("PREDICT →", response2);
// PREDICT → "The answer is 4."

// ---- 4. PredictMessages ----
const response3 = await llm.predictMessages([
  new SystemMessage("You are a helpful assistant."),
  new HumanMessage("Tell me a joke about AI."),
]);
console.log("PREDICT MESSAGES →", response3.content);
// PREDICT MESSAGES → "Why did the AI cross the road? To optimize the chicken's path!"

// ---- 5. Generate multiple completions ----
const response4 = await llm.generate([
  "Translate 'cat' into French",
  "Translate 'dog' into German",
]);
console.log("GENERATE →", response4.generations);
// GENERATE → [["chat"], ["Hund"]]

// ---- 6. Generate from prompt template ----
const prompt = new PromptTemplate({
  template: "Translate the following word into Spanish: {word}",
  inputVariables: ["word"],
});
const formattedPrompt = await prompt.format({ word: "Hello" });
const response5 = await llm.generatePrompt([formattedPrompt]);
console.log("GENERATE PROMPT →", response5.generations);
// GENERATE PROMPT → [["Hola"]]

// ---- 7. Batch calls ----
const response6 = await llm.batch([
  "What is 5+5?",
  "What is the capital of India?",
]);
console.log("BATCH →", response6);
// BATCH → ["10", "New Delhi"]

// ---- 8. Stream output ----
console.log("STREAM →");
for await (const chunk of await llm.stream("Tell me a story about space travel")) {
  process.stdout.write(chunk);
}
// STREAM → "Once upon a time... astronauts explored Mars..." (chunked output)

// ---- 9. StreamEvents (structured) ----
console.log("STREAM EVENTS →");
for await (const event of await llm.streamEvents("Write a haiku about rain")) {
  console.log(event);
}
// STREAM EVENTS → { type: 'token', value: 'Raindrops fall softly...' } (multiple)

// ---- 10. With fallback models ----
const llmWithFallback = llm.withFallbacks([
  new OpenAI({ modelName: "gpt-3.5-turbo" }),
]);
const response7 = await llmWithFallback.call("Fallback test: What is 10*10?");
console.log("WITH FALLBACK →", response7);
// WITH FALLBACK → "The answer is 100."

// ---- 11. With config (tags, metadata, callbacks) ----
const response8 = await llm
  .withConfig({ tags: ["special-run"], metadata: { runId: "12345" } })
  .call("Who won the FIFA 2018 World Cup?");
console.log("WITH CONFIG →", response8);
// WITH CONFIG → "France won the 2018 FIFA World Cup."

// ---- 12. With retry ----
const response9 = await llm
  .withRetry([100, 200, 500])
  .call("Retry test: Give me a random number");
console.log("WITH RETRY →", response9);
// WITH RETRY → "42"

// ---- 13. With listeners (debug hooks) ----
const response10 = await llm
  .withListeners({
    onStart: () => console.log("Started request..."),
    onEnd: () => console.log("Request finished!"),
  })
  .call("Say hello with listeners.");
console.log("WITH LISTENERS →", response10);
// Started request...
// Request finished!
// WITH LISTENERS → "Hello!"

// ---- 14. As Tool (for agent use) ----
const toolLLM = llm.asTool();
const response11 = await toolLLM.invoke("Tool test: give a synonym of happy");
console.log("AS TOOL →", response11);
// AS TOOL → "joyful"

// ---- 15. Structured output ----
const schema = z.object({ color: z.string(), fruit: z.string() });
const structuredLLM = llm.withStructuredOutput(schema);
const response12 = await structuredLLM.invoke("Return a random fruit and its color");
console.log("STRUCTURED OUTPUT →", response12);
// STRUCTURED OUTPUT → { fruit: "banana", color: "yellow" }

// ---- 16. Introspection ----
console.log("IDENTIFYING PARAMS →", llm.identifyingParams());
// IDENTIFYING PARAMS → { modelName: 'gpt-4o-mini', temperature: 0.7, ... }

console.log("INVOCATION PARAMS →", llm.invocationParams());
// INVOCATION PARAMS → { model: 'gpt-4o-mini', max_tokens: 200, ... }

console.log("NUM TOKENS (estimate) →", await llm.getNumTokens("How many tokens am I?"));
// NUM TOKENS (estimate) → 6

console.log("MODEL NAME →", llm.getName());
// MODEL NAME → "gpt-4o-mini"

console.log("SERIALIZED →", llm.serialize());
// SERIALIZED → { _type: "openai", model: "gpt-4o-mini", ... }

// ---- 17. JSON output ----
console.log("TO JSON →", JSON.stringify(llm.toJSON(), null, 2));
// TO JSON → {
//   "id": "openai-123",
//   "model": "gpt-4o-mini",
//   "temperature": 0.7,
//   ...
// }
