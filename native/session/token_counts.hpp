#pragma once

// Counts are per request. A token can produce no visible text, and a forced
// transition may insert several tokens in one decode.
class TokenCounts {
    uint32_t thought = 0, answer = 0, sent = 0;
    Clock::time_point last{};

    void publish(Clock::time_point now) {
        frame('C', "{\"thinking_tokens\":" + std::to_string(thought) +
                   ",\"answer_tokens\":" + std::to_string(answer) + "}");
        last = now;
        sent = total();
    }

public:
    uint32_t thinking_tokens() const { return thought; }
    uint32_t answer_tokens() const { return answer; }
    uint32_t total() const { return thought + answer; }

    // Called after any H/T frame belonging to the token.
    void token(bool thinking, Clock::time_point now) {
        if (thinking) ++thought;
        else ++answer;
        if (total() == 1 || answer == 1 || now - last >= std::chrono::milliseconds(100))
            publish(now);
    }
    void close_thinking(uint32_t inserted, Clock::time_point now) {
        thought += inserted;
        publish(now);
    }
    void finish(Clock::time_point now) {
        if (total() != sent) publish(now);
    }
};
