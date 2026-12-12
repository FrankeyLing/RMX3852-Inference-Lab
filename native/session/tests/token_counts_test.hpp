#pragma once
#include "token_counts.hpp"

static void verify_token_counts() {
    using namespace std::chrono_literals;
    const Clock::time_point start{};
    auto expect = [](uint32_t thought, uint32_t answer) {
        assert(count_frames.size() == 1);
        assert(count_frames.front() == "{\"thinking_tokens\":" + to_string(thought) +
               ",\"answer_tokens\":" + to_string(answer) + "}");
        count_frames.clear();
    };

    // A direct reply starts in the answer channel even when Gemma has permission to think.
    TokenCounts direct;
    direct.token(false, start);
    expect(0, 1);
    direct.finish(start + 1ms);
    assert(count_frames.empty());

    // Opening control tokens and split characters still count without a text frame.
    TokenCounts natural;
    natural.token(true, start);
    expect(1, 0);
    natural.token(true, start + 99ms);
    assert(count_frames.empty());
    natural.token(true, start + 100ms);
    expect(3, 0);
    natural.close_thinking(1, start + 101ms);
    expect(4, 0);
    natural.token(false, start + 102ms);
    expect(4, 1);
    natural.token(false, start + 150ms);
    assert(count_frames.empty());
    natural.token(false, start + 202ms);
    expect(4, 3);
    natural.token(false, start + 210ms);
    natural.finish(start + 215ms);
    expect(4, 4);
    assert(natural.total() == 8);

    // Only the three inserted delimiter tokens count, not the discarded candidate.
    TokenCounts forced;
    for (int i = 0; i < 2045; ++i) forced.token(true, start);
    expect(1, 0);
    forced.close_thinking(3, start + 10ms);
    expect(2048, 0);
    for (int i = 0; i < 512; ++i) forced.token(false, start + 11ms);
    expect(2048, 1);
    forced.finish(start + 12ms);
    expect(2048, 512);
    assert(forced.thinking_tokens() == 2048 && forced.answer_tokens() == 512 && forced.total() == 2560);

    // A prompt-supplied opening marker may be followed immediately by the closing marker.
    TokenCounts empty;
    empty.close_thinking(1, start);
    expect(1, 0);
    empty.token(false, start + 1ms);
    expect(1, 1);
    empty.finish(start + 500ms);
    assert(count_frames.empty());
    puts("PASS live counters: direct answer, timed updates, natural and forced closure, first answer and final flush");
}
