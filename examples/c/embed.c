/*
 * The C example of the asirl interface (plan step 31): loads the model of
 * the directory named on the command line, embeds one text and prints the
 * dimension and the first values of the vector. It uses the published
 * interface alone, runtime/include/asirl.h, and links the static library:
 *
 *   clang -std=c11 -Wall -Wextra -Werror -I runtime/include examples/c/embed.c target/release/libasirl.a -lobjc -framework Foundation -framework Metal -o build/examples/embed-c
 *   build/examples/embed-c models/all-MiniLM-L6-v2 "A sentence to embed."
 *
 * `make examples` builds it. Every object the calls hand out is released
 * on every path, which is what the header's ownership rules ask.
 */

#include <stdio.h>
#include <stdlib.h>

#include "asirl.h"

static int report(const char *what, int32_t status, asirl_error *error) {
    fprintf(stderr, "%s failed with code %d: %s\n", what, (int)status, asirl_error_message(error));
    asirl_error_free(error);
    return EXIT_FAILURE;
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3) {
        fprintf(stderr, "usage: %s <model directory> [text]\n", argv[0]);
        return 2;
    }
    const char *text = argc == 3 ? argv[2] : "The quick brown fox jumps over the lazy dog.";

    printf("asirl %s\n", asirl_version());

    asirl_model *model = NULL;
    asirl_error *error = NULL;
    int32_t status = asirl_model_load(argv[1], NULL, &model, &error);
    if (status != ASIRL_OK) {
        return report("asirl_model_load", status, error);
    }
    printf("loaded in %.3f s: dimension %zu, token limit %zu\n", asirl_model_load_seconds(model),
           asirl_model_dimension(model), asirl_model_token_limit(model));

    const char *texts[1] = {text};
    asirl_result *result = NULL;
    status = asirl_embed(model, texts, 1, NULL, &result, &error);
    if (status != ASIRL_OK) {
        asirl_model_release(model);
        return report("asirl_embed", status, error);
    }

    size_t dimension = asirl_result_dimension(result);
    const float *vector = asirl_result_vector(result, 0);
    printf("%zu tokens%s, %zu dimensions:", asirl_result_tokens(result, 0),
           asirl_result_shortened(result, 0) ? " (shortened)" : "", dimension);
    for (size_t i = 0; i < dimension && i < 8; i++) {
        printf(" %.6f", (double)vector[i]);
    }
    printf("%s\n", dimension > 8 ? " ..." : "");

    asirl_result_release(result);
    asirl_model_release(model);
    return EXIT_SUCCESS;
}
