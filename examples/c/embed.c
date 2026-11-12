/*
 * The C example of the asima interface (plan step 31): loads the model of
 * the directory named on the command line, embeds one text and prints the
 * dimension and the first values of the vector. It uses the published
 * interface alone, runtime/include/asima.h, and links the static library:
 *
 *   clang -std=c11 -Wall -Wextra -Werror -I runtime/include examples/c/embed.c target/release/libasima.a -lobjc -framework Foundation -framework Metal -o build/examples/embed-c
 *   build/examples/embed-c models/all-MiniLM-L6-v2 "A sentence to embed."
 *
 * `make examples` builds it. Every object the calls hand out is released
 * on every path, which is what the header's ownership rules ask.
 */

#include <stdio.h>
#include <stdlib.h>

#include "asima.h"

static int report(const char *what, int32_t status, asima_error *error) {
    fprintf(stderr, "%s failed with code %d: %s\n", what, (int)status, asima_error_message(error));
    asima_error_free(error);
    return EXIT_FAILURE;
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3) {
        fprintf(stderr, "usage: %s <model directory> [text]\n", argv[0]);
        return 2;
    }
    const char *text = argc == 3 ? argv[2] : "The quick brown fox jumps over the lazy dog.";

    printf("asima %s\n", asima_version());

    asima_model *model = NULL;
    asima_error *error = NULL;
    int32_t status = asima_model_load(argv[1], NULL, &model, &error);
    if (status != ASIMA_OK) {
        return report("asima_model_load", status, error);
    }
    printf("loaded in %.3f s: dimension %zu, token limit %zu\n", asima_model_load_seconds(model),
           asima_model_dimension(model), asima_model_token_limit(model));

    const char *texts[1] = {text};
    asima_result *result = NULL;
    status = asima_embed(model, texts, 1, NULL, &result, &error);
    if (status != ASIMA_OK) {
        asima_model_release(model);
        return report("asima_embed", status, error);
    }

    size_t dimension = asima_result_dimension(result);
    const float *vector = asima_result_vector(result, 0);
    printf("%zu tokens%s, %zu dimensions:", asima_result_tokens(result, 0),
           asima_result_shortened(result, 0) ? " (shortened)" : "", dimension);
    for (size_t i = 0; i < dimension && i < 8; i++) {
        printf(" %.6f", (double)vector[i]);
    }
    printf("%s\n", dimension > 8 ? " ..." : "");

    asima_result_release(result);
    asima_model_release(model);
    return EXIT_SUCCESS;
}
