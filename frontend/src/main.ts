import { Subscription, UiSchema } from "@effect/ui"
import { BrowserHost, Html } from "@effect/ui/html"
import { Effect, Layer, Schema, Stream } from "effect"
import { generate, generationEvent, tasks, writingInput } from "./generation"
import "./style.css"

const model = Schema.Struct({
  prompt: Schema.String,
  source: Schema.String,
  references: Schema.String,
  target: Schema.String,
  task: Schema.String,
  contextMode: Schema.Literals(["full", "selective", "references"]),
  outputLimit: Schema.String,
  activeRequest: Schema.NullOr(writingInput),
  requestId: Schema.Number,
  output: Schema.String,
  disclosure: Schema.String,
  status: Schema.String,
  error: Schema.Boolean,
})

const message = UiSchema.TaggedEnum({
  Edited: { value: Schema.String },
  SourceEdited: { value: Schema.String },
  ReferencesEdited: { value: Schema.String },
  TargetEdited: { value: Schema.String },
  TaskChanged: { value: Schema.String },
  ContextChanged: { value: Schema.String },
  LimitChanged: { value: Schema.String },
  Submitted: {},
  Stopped: {},
  Received: { id: Schema.Number, event: generationEvent },
})

const Writing = Html.component({ name: "Writing", model, message }).make({
  init: () => ({
    prompt: "",
    source: "",
    references: "",
    target: "",
    task: "",
    contextMode: "full",
    outputLimit: "",
    activeRequest: null,
    requestId: 0,
    output: "",
    disclosure: "",
    status: "",
    error: false,
  }),
  update: {
    Edited: ($, { value }) => $.evolve({ prompt: value }),
    SourceEdited: ($, { value }) => $.evolve({ source: value }),
    ReferencesEdited: ($, { value }) => $.evolve({ references: value }),
    TargetEdited: ($, { value }) => $.evolve({ target: value }),
    TaskChanged: ($, { value }) => $.evolve({ task: value }),
    ContextChanged: ($, { value }) => $.evolve({
      contextMode: value === "selective" || value === "references" ? value : "full",
    }),
    LimitChanged: ($, { value }) => $.evolve({ outputLimit: value }),
    Submitted: ($) => {
      const prompt = $.model.prompt.trim()
      if (!prompt || $.model.activeRequest !== null) return $.model
      return $.evolve({
        activeRequest: {
          prompt,
          source: $.model.source || null,
          references: $.model.references || null,
          target: $.model.target || null,
          task: $.model.task || null,
          context_mode: $.model.contextMode,
          max_output_tokens: $.model.outputLimit ? Number($.model.outputLimit) : null,
        },
        requestId: (id) => id + 1,
        output: "",
        disclosure: "",
        status: $.model.target ? "Revising excerpt…" : "Generating…",
        error: false,
      })
    },
    Stopped: ($) => $.evolve({ activeRequest: null, status: "Stopped." }),
    Received: ($, { id, event }) => {
      if ($.model.activeRequest === null || id !== $.model.requestId) return $.model
      switch (event.type) {
        case "start": return $.evolve({ disclosure: event.disclosure })
        case "text": return $.evolve({ output: (output) => output + event.text })
        case "replace": return $.evolve({ output: event.text })
        case "done": {
          const status = event.metrics.finish === "length"
            ? "Token limit reached. The draft may be incomplete."
            : "Generation complete."
          const source = event.source_use
          const covered = source?.spans.reduce((total, span) => total + span.end - span.start, 0)
          let context = ""
          if (source?.mode === "references") {
            context = " Revised from the supplied references."
          } else if (source?.mode === "selective" && covered !== source.source_chars) {
            context = ` Used ${source.spans.length} source excerpts.`
          }
          const rolling = event.metrics.rolling_omitted_chars
            ? " The writer continued from recent draft text."
            : ""
          return $.evolve({ activeRequest: null, status: status + context + rolling })
        }
        case "error": return $.evolve({ activeRequest: null, status: event.message, error: true })
      }
    },
  },
  subscriptions: ({ model: { activeRequest, requestId } }) => [
    activeRequest !== null && Subscription.make("generate", requestId, () =>
      generate(activeRequest).pipe(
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
      h.textarea.attr("id", "prompt").attr("rows", "5").attr("maxlength", "400000")
        .attr("placeholder", "Describe what to write or change, who it’s for, and what to keep.")
        .value(state.prompt).on("input", ({ value }) => message.Edited({ value })),
      h.details.children(
        h.summary.children("Source and editing options"),
        h.label.attr("for", "task").children("Task"),
        h.select.attr("id", "task").value(state.task)
          .on("change", ({ value }) => message.TaskChanged({ value }))
          .children(h.option.attr("value", "").children("Use my prompt"), ...tasks.map(
            ([value, label]) => h.option.attr("value", value).children(label),
          )),
        h.label.attr("for", "source").children("Source text"),
        h.textarea.attr("id", "source").attr("rows", "6").attr("maxlength", "400000")
          .value(state.source).on("input", ({ value }) => message.SourceEdited({ value })),
        h.label.attr("for", "target").children("Excerpt to revise"),
        h.textarea.attr("id", "target").attr("rows", "2").attr("maxlength", "40000")
          .attr("placeholder", "Optional. Paste an exact, unique excerpt to lock the surrounding text.")
          .value(state.target).on("input", ({ value }) => message.TargetEdited({ value })),
        h.label.attr("for", "references").children("Reference material"),
        h.textarea.attr("id", "references").attr("rows", "3").attr("maxlength", "400000")
          .attr("placeholder", "Optional. Supply facts, author notes, or examples.")
          .value(state.references).on("input", ({ value }) => message.ReferencesEdited({ value })),
        h.label.attr("for", "context").children("Source context"),
        h.select.attr("id", "context").value(state.contextMode)
          .on("change", ({ value }) => message.ContextChanged({ value }))
          .children(
            h.option.attr("value", "full").children("Full source"),
            h.option.attr("value", "selective").children("Select relevant excerpts"),
            h.option.attr("value", "references").children("References only (locked revision)"),
          ),
        h.label.attr("for", "output-limit").children("Output token limit"),
        h.input.attr("id", "output-limit").attr("type", "number")
          .attr("min", "1").attr("max", "32768").attr("placeholder", "Profile default")
          .value(state.outputLimit).on("input", ({ value }) => message.LimitChanged({ value })),
      ),
      h.div.class("actions").children(
        state.activeRequest === null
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
