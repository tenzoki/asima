/*
 * The C example of asirl's generation interface (plan step 53): loads the
 * generative model of the directory named on the command line with the
 * cache directory named second, streams a reply to one user message piece
 * by piece, then prints the token count and the stop cause. It uses the
 * published interface alone, runtime/include/asirl.h:
 *
 *   build/examples/generate-c models/qwen3.5-9b build/asirl-cache "Name three rivers."
 *
 * `make examples` builds it and runs it where the model is fetched and its
 * cached file lies in build/asirl-cache/. The routed configuration of a
 * generative model runs from a file the runtime derives once into the
 * cache directory; this program never builds one, because a load that
 * finds none builds it, which takes minutes and gigabytes. Every object the
 * calls hand out is released on every path.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asirl.h"

static int report(const char *what, int32_t status, asirl_error *error) {
    fprintf(stderr, "%s failed with code %d: %s\n", what, (int)status, asirl_error_message(error));
    asirl_error_free(error);
    return EXIT_FAILURE;
}

static const char *cause_name(int32_t cause) {
    switch (cause) {
    case ASIRL_STOP_END_TOKEN:
        return "end_token";
    case ASIRL_STOP_SEQUENCE:
        return "stop_sequence";
    case ASIRL_STOP_LIMIT:
        return "limit";
    default:
        return "none";
    }
}

int main(int argc, char **argv) {
    if (argc < 3 || argc > 4) {
        fprintf(stderr, "usage: %s <model directory> <cache directory> [message]\n", argv[0]);
        return 2;
    }
    const char *message = argc == 4 ? argv[3] : "Name three rivers of Europe, one per line.";

    printf("asirl %s\n", asirl_version());

    asirl_load_options load = {0};
    load.cache_dir = argv[2];
    asirl_model *model = NULL;
    asirl_error *error = NULL;
    int32_t status = asirl_model_load(argv[1], &load, &model, &error);
    if (status != ASIRL_OK) {
        return report("asirl_model_load", status, error);
    }
    if (asirl_model_kind(model) != ASIRL_KIND_GENERATE) {
        fprintf(stderr, "%s is no generative model\n", argv[1]);
        asirl_model_release(model);
        return EXIT_FAILURE;
    }
    printf("loaded in %.3f s\n", asirl_model_load_seconds(model));

    /* A conversation of a system and a user message, thinking off (a
     * template variable the 9B's template reads and the 14B's ignores). */
    asirl_message messages[2] = {
        {.role = "system", .content = "You are a concise assistant.", .reasoning_content = NULL},
        {.role = "user", .content = message, .reasoning_content = NULL},
    };
    asirl_template_variable variables[1] = {{.name = "enable_thinking", .value_json = "false"}};
    asirl_prompt prompt = {
        .text = NULL, .messages = messages, .message_count = 2, .variables = variables, .variable_count = 1};
    asirl_generate_options options = {0};
    options.max_tokens = 64;

    asirl_generation *generation = NULL;
    status = asirl_generate_start(model, &prompt, &options, &generation, &error);
    if (status != ASIRL_OK) {
        asirl_model_release(model);
        return report("asirl_generate_start", status, error);
    }
    printf("prompt of %zu tokens:\n", asirl_generation_prompt_tokens(generation));
    asirl_piece piece;
    while ((status = asirl_generate_next(generation, &piece, &error)) == ASIRL_OK) {
        fwrite(piece.text, 1, piece.length, stdout);
        fflush(stdout);
    }
    if (status != ASIRL_DONE) {
        asirl_generation_release(generation);
        asirl_model_release(model);
        return report("asirl_generate_next", status, error);
    }
    printf("\n%zu tokens, stopped by %s\n", asirl_generation_token_count(generation),
           cause_name(asirl_generation_stop_cause(generation)));

    asirl_generation_release(generation);
    asirl_model_release(model);
    return EXIT_SUCCESS;
}
