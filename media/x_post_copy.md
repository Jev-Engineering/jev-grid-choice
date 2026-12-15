# X Launch Copy — TypeSafe × Jev Grid Choice

Co-authored by **Claude Opus / Fable** (brand identity, storyboard & ElevenLabs v3 expressive voiceover script), **GPT-6.2 Astra** (editorial visual plates, Frame-0 hook, choreography & X retention critique), and **Gemini 4 Neon** (live `jev-1.14.0` benchmark, Python + FFmpeg compositor & standalone repository engineering).

## Main Post (attach `jev_grid_choice_x.mp4`)

> 19 pink decoys. It picked this one. 🎯
>
> The trick? Jev doesn't guess a bounding box. It draws a chessboard over the image first, asks ONE 49-way `Choice` question, then zooms into the winning square and snaps.
>
> 83.54 overall. Next-best method scored 66.01.
> 0.04¢ per image.
>
> Watch it rewind 👇
> #TypeSafe #Jev

## Technical Reply

> `jev-1.14.0` numbers, for the skeptics (8 hard synthetic scenes, 10 unique pure-code + Jev architectures):
>
> • Macro F1 `0.917` · Hard-Scene F1 `0.889`
> • `0.85` IoU on a 90° rotated dark-mode monochrome mark (2 calls, `0.15s`)
> • `0.71` IoU on a 74px Waldo inside a `2800×2000` collage
> • Negative control: `0/0` false positives across all 10 methods
> • `2.4` calls/scene · `0.45s` mean API latency
> • `$0.00321` total for all 8 scenes (`$0.0004` / image)
>
> Top 6 leaderboard:
> 1. Set-of-Mark Grid Choice — `83.54`
> 2. Priority-Queue Quadtree — `66.01`
> 3. Classical CV + Jev — `64.23`
> 4. Tomographic Strip Projection — `63.75`
> 5. Iterative Box Servoing — `61.84`
> 6. Single-Shot Companion Noul + Box — `52.71`
>
> Standalone open-source repo: https://github.com/Jev-Engineering/jev-grid-choice
>
> Grid first, coordinates second.
