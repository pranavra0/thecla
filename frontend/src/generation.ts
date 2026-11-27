import { Effect, Schema, Stream } from "effect"

export const generationEvent = Schema.Union([
  Schema.Struct({ type: Schema.Literal("start"), disclosure: Schema.String }),
  Schema.Struct({ type: Schema.Literal("text"), text: Schema.String }),
  Schema.Struct({ type: Schema.Literal("replace"), text: Schema.String }),
  Schema.Struct({
    type: Schema.Literal("done"),
    metrics: Schema.Struct({ finish: Schema.NullOr(Schema.String) }),
  }),
  Schema.Struct({ type: Schema.Literal("error"), message: Schema.String }),
])

type GenerationEvent = typeof generationEvent.Type
const decode = Schema.decodeEffect(Schema.fromJsonString(generationEvent))

export function generate(prompt: string): Stream.Stream<GenerationEvent, unknown> {
  return Stream.unwrap(Effect.gen(function* () {
    const response = yield* Effect.tryPromise({
      try: (signal) => fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt }),
        signal,
      }),
      catch: () => new Error("Could not reach the generation server."),
    })

    if (response.status === 422) {
      return yield* Effect.fail(new Error("Enter a prompt of 1 to 12,000 characters."))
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
