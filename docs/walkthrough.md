# Walkthrough: a real classifier

This goes through one real file from start to finish. Three ideas about where the model fails are tested, and one of them doesn't hold up.

The numbers were made on 30 December 2026 with version 0.2.0, by calling the tools directly. In a chat, the agent calls the same tools for you. Its choice of words and rules will differ, and so can the map: its positions depend on the versions of a few libraries. The rows that are held back depend only on the file, so the same file and rule give the same counts.

## The data

[BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets) holds 13,083 questions to an online bank, each labelled with one of 77 topics. It is by PolyAI, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and comes from Casanueva et al. (2020), [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807). The questions quoted below are unchanged.

From the folder of this repository, this trains a simple classifier on 10,003 questions and saves its answers to another 3,080:

```
uv run python examples/banking77.py predictions
```

It gets 440 of them wrong, so it is 85.7% accurate.

## 1. Load it

Add the full path of the new `predictions` folder to `OFFDIAGONAL_ROOTS`, as described in [Your own files](../README.md#your-own-files), and restart the chat app. Then ask:

> Load banking77.csv and show me its error map.

Half of the rows are held back now. The map and the agent see the other 1,541, of which 220 are wrong.

## 2. Look around

In a group of questions about disposable cards, 9 of 39 rows are wrong, which is 23.1% against 14.0% elsewhere. Click it, or draw around it, and ask what is going on. The agent gets the words that set the group apart ("disposable", "virtual", "cards"), the labels that get mixed up, and examples:

| Question | Correct topic | The model said |
|---|---|---|
| Payments from my disposable virtual card don't work | `virtual_card_not_working` | `get_disposable_virtual_card` |
| What are disposable cards? | `get_disposable_virtual_card` | `disposable_card_limits` |

Another group is about proving who you are, with 8 of 40 wrong. "Why can't I verify my identity?" is taken for a question about how to do it.

## 3. Write the ideas down first

Three ideas come out of this. All three look right on the rows on the map:

| Idea | Rule | Wrong, on the map | Other rows |
|---|---|---|---|
| Virtual or disposable cards are hard | text contains "virtual" or "disposable" | 28.6% of 77 | 13.5% |
| Proving your identity is hard | text contains "identity" | 20.0% of 35 | 14.1% |
| Very short questions are hard | 6 words or fewer | 17.8% of 303 | 13.4% |

## 4. Test them on the held-out rows

> Test these three ideas on the held-out rows.

| Idea | Wrong, held out | Other rows | Difference (95% interval) | Corrected p | Verdict |
|---|---|---|---|---|---|
| Virtual or disposable cards | 27.3% of 77 | 13.6% | +13.7 points (4.8 to 24.6) | 0.005 | **supported** |
| Proving your identity | 18.9% of 53 | 14.1% | +4.7 points (−3.8 to 17.3) | 0.216 | **not supported** |
| Very short questions | 19.0% of 295 | 13.2% | +5.8 points (1.3 to 11.0) | 0.016 | **supported** |

The corrected p-values are those after all three tests. The first one was 0.002 when it was the only idea, and rose as the others were added.

## What this does and doesn't say

- **Virtual and disposable cards hold up as a weak spot.** They cover 9.5% of all held-out errors. The labels that get mixed up suggest what to look at next: whether those topics overlap.
- **Short questions are a weaker one, but a wide one.** The difference is small, yet they cover 25.5% of the errors.
- **The identity idea isn't disproved.** Its error rate is higher here too. With 53 rows, a difference of that size is common by chance, so there is no good reason to believe it yet. Its examples were convincing, which is exactly why the test exists.
- **None of this says why.** Short questions may be hard because they are short, or because people ask certain things briefly.
- BANKING77 has many questions that are almost the same. Only exact copies are kept in one half, so the two halves are more alike than new questions from customers would be.

Trying the identity idea again with slightly different words until one passes would be the wrong next step. Every attempt counts and makes all of them harder to pass. More data would be the right one.
