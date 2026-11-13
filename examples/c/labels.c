/*
 * The C example of the label calls (plan step 42): loads the model of the
 * directory named on the command line, asks which call it answers, and
 * either labels every token of one text (a token classifier such as
 * sat-3l-sm or the named-entity model) or labels one pair of texts (a
 * sequence classifier such as the zero-shot classifier). It uses the
 * published interface alone, runtime/include/asima.h, and links the static
 * library:
 *
 *   clang -std=c11 -Wall -Wextra -Werror -I runtime/include examples/c/labels.c target/release/libasima.a -lobjc -framework Foundation -framework Metal -o build/examples/labels-c
 *   build/examples/labels-c models/sat-3l-sm "Ein Satz. Und noch einer."
 *   build/examples/labels-c models/bge-m3-zeroshot-v2.0-c "The Commission shall adopt implementing acts." "This sentence imposes an obligation."
 *
 * `make examples` builds it and runs it where the model is fetched. Every
 * object the calls hand out is released on every path, which is what the
 * header's ownership rules ask. A text over the token limit is refused
 * here (`refuse_over_limit`), to show the caller's choice; without the
 * flag it would be shortened and `asima_result_shortened` would say so.
 */

#include <stdio.h>
#include <stdlib.h>

#include "asima.h"

static int report(const char *what, int32_t status, asima_error *error) {
    fprintf(stderr, "%s failed with code %d: %s\n", what, (int)status, asima_error_message(error));
    asima_error_free(error);
    return EXIT_FAILURE;
}

/* Labels every token of `text` and prints one line per token: the id, the
 * label's name and the probability the label was decided from. */
static int label_tokens(asima_model *model, const char *text) {
    const char *texts[1] = {text};
    asima_label_options options = {0};
    options.refuse_over_limit = 1;
    asima_result *result = NULL;
    asima_error *error = NULL;
    int32_t status = asima_label_tokens(model, texts, 1, &options, &result, &error);
    if (status != ASIMA_OK) {
        return report("asima_label_tokens", status, error);
    }
    size_t tokens = asima_result_tokens(result, 0);
    const uint32_t *ids = asima_result_ids(result, 0);
    const uint32_t *labels = asima_result_labels(result, 0);
    const float *scores = asima_result_scores(result, 0);
    printf("%zu tokens, %zu label names\n", tokens, asima_result_label_count(result));
    for (size_t i = 0; i < tokens; i++) {
        printf("  %6u  %-12s %.3f\n", (unsigned)ids[i], asima_result_label_name(result, labels[i]), (double)scores[i]);
    }
    asima_result_release(result);
    return EXIT_SUCCESS;
}

/* Labels the pair and prints the chosen label and every class probability. */
static int label_pair(asima_model *model, const char *first, const char *second) {
    asima_pair pairs[1] = {{first, second}};
    asima_label_options options = {0};
    options.refuse_over_limit = 1;
    asima_result *result = NULL;
    asima_error *error = NULL;
    int32_t status = asima_label_pairs(model, pairs, 1, &options, &result, &error);
    if (status != ASIMA_OK) {
        return report("asima_label_pairs", status, error);
    }
    size_t classes = asima_result_label_count(result);
    const uint32_t *label = asima_result_labels(result, 0);
    const float *probabilities = asima_result_scores(result, 0);
    printf("%zu tokens, label %s\n", asima_result_tokens(result, 0), asima_result_label_name(result, label[0]));
    for (size_t i = 0; i < classes; i++) {
        printf("  %-16s %.4f\n", asima_result_label_name(result, i), (double)probabilities[i]);
    }
    asima_result_release(result);
    return EXIT_SUCCESS;
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 4) {
        fprintf(stderr, "usage: %s <model directory> [text | premise hypothesis]\n", argv[0]);
        return 2;
    }
    printf("asima %s\n", asima_version());

    asima_model *model = NULL;
    asima_error *error = NULL;
    int32_t status = asima_model_load(argv[1], NULL, &model, &error);
    if (status != ASIMA_OK) {
        return report("asima_model_load", status, error);
    }
    int32_t kind = asima_model_kind(model);
    printf("loaded in %.3f s: kind %d, token limit %zu\n", asima_model_load_seconds(model), (int)kind,
           asima_model_token_limit(model));

    int outcome;
    if (kind == ASIMA_KIND_LABEL_TOKENS) {
        outcome = label_tokens(model, argc >= 3 ? argv[2] : "Das ist ein Satz. Und noch einer, der weitergeht.");
    } else if (kind == ASIMA_KIND_LABEL_PAIRS) {
        const char *first = argc >= 3 ? argv[2] : "The Commission shall adopt implementing acts.";
        const char *second = argc == 4 ? argv[3] : "This sentence imposes an obligation.";
        outcome = label_pair(model, first, second);
    } else {
        fprintf(stderr, "%s answers asima_embed, not a label call; examples/c/embed.c shows that\n", argv[1]);
        outcome = EXIT_FAILURE;
    }
    asima_model_release(model);
    return outcome;
}
