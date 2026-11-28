import { Effect, Schema, Stream } from "effect"

export const tasks = [
  ["compose", "Compose"],
  ["continue", "Continue"],
  ["rewrite", "Rewrite"],
  ["naturalize", "Make prose more natural"],
  ["copyedit", "Copyedit"],
  ["adapt", "Adapt to a voice"],
] as const

export const writingInput = Schema.Struct({
  prompt: Schema.String,
  source: Schema.NullOr(Schema.String),
  references: Schema.NullOr(Schema.String),
  target: Schema.NullOr(Schema.String),
  task: Schema.NullOr(Schema.String),
  context_mode: Schema.Literals(["full", "selective", "references"]),
  max_output_tokens: Schema.NullOr(Schema.Number),
})

export const generationEvent = Schema.Union([
  Schema.Struct({ type: Schema.Literal("start"), disclosure: Schema.String }),
  Schema.Struct({ type: Schema.Literal("text"), text: Schema.String }),
  Schema.Struct({ type: Schema.Literal("replace"), text: Schema.String }),
  Schema.Struct({
    type: Schema.Literal("done"),
    metrics: Schema.Struct({
      finish: Schema.NullOr(Schema.String),
      rolling_omitted_chars: Schema.optionalKey(Schema.Number),
    }),
    source_use: Schema.NullOr(Schema.Struct({
      mode: Schema.Literals(["full", "selective", "references"]),
      source_chars: Schema.Number,
      spans: Schema.Array(Schema.Struct({ start: Schema.Number, end: Schema.Number })),
    })),
  }),
  Schema.Struct({ type: Schema.Literal("error"), message: Schema.String }),
])

type GenerationEvent = typeof generationEvent.Type
const decode = Schema.decodeEffect(Schema.fromJsonString(generationEvent))

export function generate(input: typeof writingInput.Type): Stream.Stream<GenerationEvent, unknown> {
  return Stream.unwrap(Effect.gen(function* () {
    const response = yield* Effect.tryPromise({
      try: (signal) => fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(input),
        signal,
      }),
      catch: () => new Error("Could not reach the generation server."),
    })

    if (response.status === 422) {
      const errorInfo = yield* Effect.tryPromise({
        try: () => response.json() as Promise<{ detail?: { msg: string }[] }>,
        catch: () => new Error("Check the assignment, source, and excerpt."),
      })
      const detail = errorInfo.detail?.[0]?.msg?.replace(/^Value error, /, "")
      return yield* Effect.fail(new Error(detail || "Check the assignment, source, and excerpt."))
    }
    if (!response.ok || !response.body) {
      return yield* Effect.fail(new Error(`Generation request failed (HTTP ${response.status}).`))
    }

    const body = response.body
    return Stream.fromReadableStream({
      evaluate: () => body,
      onError: () => new Error("The generation stream was interrupted."),
    }).pipe(
      Stream.decodeText(),
      Stream.splitLines,
      Stream.filter((line) => line.trim().length > 0),
      Stream.mapEffect((line) => decode(line)),
    )
  }))
}
