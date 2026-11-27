import { Subscription, UiSchema } from "@effect/ui"
import { BrowserHost, Html } from "@effect/ui/html"
import { Effect, Layer, Schema, Stream } from "effect"
import { generate, generationEvent } from "./generation"
import "./style.css"

const model = Schema.Struct({
  prompt: Schema.String,
  activePrompt: Schema.NullOr(Schema.String),
  requestId: Schema.Number,
  output: Schema.String,
  disclosure: Schema.String,
  status: Schema.String,
  error: Schema.Boolean,
})

const message = UiSchema.TaggedEnum({
  Edited: { value: Schema.String },
  Submitted: {},
  Stopped: {},
  Received: { id: Schema.Number, event: generationEvent },
})

const Writing = Html.component({ name: "Writing", model, message }).make({
  init: () => ({
    prompt: "",
    activePrompt: null,
    requestId: 0,
    output: "",
    disclosure: "",
    status: "",
    error: false,
  }),
  update: {
    Edited: ($, { value }) => $.evolve({ prompt: value }),
    Submitted: ($) => {
      const prompt = $.model.prompt.trim()
      if (!prompt || $.model.activePrompt !== null) return $.model
      return $.evolve({
        activePrompt: prompt,
        requestId: (id) => id + 1,
        output: "",
        disclosure: "",
        status: "Generating…",
        error: false,
      })
    },
    Stopped: ($) => $.evolve({ activePrompt: null, status: "Stopped." }),
    Received: ($, { id, event }) => {
      if ($.model.activePrompt === null || id !== $.model.requestId) return $.model
      switch (event.type) {
        case "start": return $.evolve({ disclosure: event.disclosure })
        case "text": return $.evolve({ output: (output) => output + event.text })
        case "replace": return $.evolve({ output: event.text })
        case "done": return $.evolve({
          activePrompt: null,
          status: event.metrics.finish === "length" ? "Token limit reached." : "Generation complete.",
        })
        case "error": return $.evolve({ activePrompt: null, status: event.message, error: true })
      }
    },
  },
  subscriptions: ({ model: { activePrompt, requestId } }) => [
    activePrompt !== null && Subscription.make("generate", requestId, () =>
      generate(activePrompt).pipe(
        Stream.concat(Stream.make({ type: "error" as const, message: "The generation stream ended early." })),
        Stream.takeUntil((event) => event.type === "done" || event.type === "error"),
        Stream.catch((error) => Stream.make({
          type: "error" as const,
          message: error instanceof Error ? error.message : "Could not read the generation stream.",
        })),
        Stream.map((event) => message.Received({ id: requestId, event })),
      )),
  ],
  view: (h, state) => h.main(
    h.form.on("submit", message.Submitted(), { preventDefault: true }).children(
      h.label.attr("for", "prompt").children("Prompt"),
      h.textarea.attr("id", "prompt").attr("rows", "5").attr("maxlength", "12000")
        .attr("placeholder", "Describe what to write or change. Paste any source text here.")
        .value(state.prompt).on("input", ({ value }) => message.Edited({ value })),
      h.div.class("actions").children(
        state.activePrompt === null
          ? h.button.attr("type", "submit").attr("disabled", state.prompt.trim() ? undefined : "").children("Generate")
          : h.button.attr("type", "button")
            .on("click", message.Stopped(), { preventDefault: true }).children("Stop"),
      ),
    ),
    h.p.attr("role", state.error ? "alert" : "status").class("status").children(state.status),
    state.output && h.section.attr("aria-label", "Generated text").children(
      h.p.class("disclosure").children(state.disclosure),
      h.div.class("output").children(state.output),
    ),
  ),
})

const app = document.getElementById("app")
if (app === null) throw new Error("Missing application root.")
Layer.launch(BrowserHost.mount(Writing, {}, app)).pipe(Effect.runFork)
