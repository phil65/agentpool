// Conversations of AG-UI's reference client with our server (see agui_compliance.py).
// The client rejects any stream that breaks the protocol; the checks are about the rest.
import assert from "node:assert/strict";
import { HttpAgent } from "@ag-ui/client";

const base = process.argv[2];
const PICK = { name: "pick", description: "Let the user pick", parameters: { type: "object", properties: { of: { type: "number" } } } };

class App {
  constructor(agent) {
    this.agent = new HttpAgent({ url: base + agent, threadId: crypto.randomUUID() });
  }
  async run(prompt, params = {}) {
    if (prompt) this.agent.addMessage({ id: crypto.randomUUID(), role: "user", content: prompt });
    const events = [];
    await this.agent.runAgent(params, { onEvent: ({ event }) => void events.push(event) });
    return events;
  }
  get reply() {
    return this.agent.messages.at(-1).content;
  }
}

const outcome = (events) => {
  const last = events.at(-1);
  assert.equal(last.type, "RUN_FINISHED", JSON.stringify(last));
  return last.outcome;
};
const interrupt = (events) => {
  const { type, interrupts } = outcome(events);
  assert.equal(type, "interrupt");
  assert.equal(interrupts.length, 1);
  return interrupts[0];
};
const answer = ({ id }, payload) => ({ resume: [{ interruptId: id, status: "resolved", payload }] });

const checks = {
  async "a conversation goes on, and branches"(agent) {
    const app = new App(agent);
    await app.run("a");
    await app.run("b");
    assert.equal(app.reply, "turn 2: b");
    app.agent.setMessages(app.agent.messages.slice(0, 2));
    await app.run("c");
    assert.equal(app.reply, "turn 2: c");
  },
  async "reasoning is a message of its own"(agent) {
    const app = new App(agent);
    await app.run("think");
    const [thought, reply] = app.agent.messages.slice(-2);
    assert.deepEqual([thought.role, thought.content], ["reasoning", "hmm, well"]);
    assert.equal(reply.content, "thought");
    await app.run("x"); // And it can be sent back
    assert.equal(app.reply, "turn 2: x");
  },
  async "tool calls have arguments and a result"(agent) {
    const app = new App(agent);
    await app.run("weather");
    const [carrier, result] = app.agent.messages.slice(1);
    assert.equal(carrier.content, "Let me look.");
    assert.deepEqual(JSON.parse(carrier.toolCalls[0].function.arguments), { city: "Rome" });
    assert.equal(result.content, "sunny in Rome");
    assert.equal(app.reply, "results: ['sunny in Rome']");
  },
  async "approvals"(agent) {
    const app = new App(agent);
    const asked = interrupt(await app.run("remove"));
    assert.equal(asked.reason, "tool_call");
    assert.equal(asked.toolCallId, app.agent.messages.at(-1).toolCalls[0].id);
    await app.run(null, answer(asked, { approved: true }));
    assert.equal(app.reply, "results: ['removed /a']");
    const again = interrupt(await app.run("remove"));
    await app.run(null, answer(again, { approved: false, reason: "keep it" }));
    assert.match(app.reply, /keep it/);
  },
  async "subagents, and their questions"(agent) {
    const app = new App(agent);
    const events = await app.run("delegate");
    const asked = interrupt(events);
    const started = events.find((event) => event.type === "SUBAGENT_STARTED");
    assert.equal(started.name, "helper");
    assert.ok(asked.subagentRunId || agent === "remote"); // Asked on behalf of it, there
    await app.run(null, answer(asked, { approved: true }));
    assert.match(app.reply, /removed \/a/);
    await app.run("x");
    assert.equal(app.reply, "turn 2: x");
  },
  async "failures are reported"(agent) {
    const app = new App(agent);
    const events = await app.run("fail");
    assert.equal(events.at(-1).type, "RUN_ERROR");
    assert.match(events.at(-1).message, /exploded/);
    await app.run("x");
    assert.match(app.reply, /: x$/);
  },
};

const ofNativeAgents = {
  async "the application's tools"(agent) {
    const app = new App(agent);
    const { type, pendingToolCallIds } = outcome(await app.run("pick", { tools: [PICK] }));
    assert.equal(type, "success");
    assert.equal(pendingToolCallIds.length, 1);
    app.agent.addMessage({ id: "r", role: "tool", toolCallId: pendingToolCallIds[0], content: "two" });
    await app.run(null, { tools: [PICK] });
    assert.equal(app.reply, "results: ['two']");
  },
};

let failed = 0;
for (const [agent, all] of [["assistant", { ...checks, ...ofNativeAgents }], ["remote", checks]]) {
  for (const [name, check] of Object.entries(all)) {
    try {
      await check(agent);
      console.log(`ok   ${agent}: ${name}`);
    } catch (error) {
      failed += 1;
      console.log(`FAIL ${agent}: ${name}\n${error.stack ?? error}`);
    }
  }
}
process.exit(failed ? 1 : 0);
