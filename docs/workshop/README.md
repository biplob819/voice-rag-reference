# Workshop: voice RAG you can measure

A 60 minutes workshop for engineers on their own laptops. It covers how a voice assistant over your own documents is built, where its time goes, and what its published measurements say, failures included. Attendees then work hands-on with the system.

## Who it is for

Engineers who will deploy or tune a retrieval-augmented voice assistant. No GPU is needed: the exercises run on the laptop profile, which uses stand-in models and labels everything simulated.

## Agenda

- About 25 minutes of slides: the pipeline, where the time goes, what was measured, pass and fail.
- About 30 minutes of hands-on exercises: three of them, on each attendee's laptop.
- About 5 minutes for wrap-up and questions.

## Files

- [The deck](deck.md): Marp Markdown slides.
- [The exercises](exercises.md): the steps and the answers.
- [Pre-work](pre-work.md): install Docker and build the laptop profile before the session.
- [The reference architecture](../reference-architecture.md) and [the deployment guide](../deployment-guide.md): the material the deck draws on.

## The PDF

The deck is kept as Markdown, so the kit's checks read every number and link in it. The PDF for presenting is made from it, and is not committed:

```
make deck-pdf
```

This runs the Marp CLI at a pinned version, `npx --yes @marp-team/marp-cli@4.5.1`, on `docs/workshop/deck.md` and writes `docs/workshop/deck.pdf` (gitignored). It needs Node.js and a local Chrome, Edge or Firefox, which the Marp CLI uses to render the PDF.
