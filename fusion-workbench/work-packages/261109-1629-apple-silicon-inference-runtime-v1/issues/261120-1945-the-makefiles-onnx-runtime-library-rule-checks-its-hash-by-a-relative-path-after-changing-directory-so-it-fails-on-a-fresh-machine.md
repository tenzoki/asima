The Makefile's ONNX Runtime library rule checks its hash by a relative path after changing directory, so it fails on a fresh machine
---
The rule for `bench/vendor/ort/onnxruntime_arm64.dylib` (`Makefile`, line 348) runs `cd bench/ort-go && … go mod download && cp … $(CURDIR)/$@ && chmod u+w $(CURDIR)/$@ && echo "$(ORT_LIBRARY_SHA256)  $@" | shasum -a 256 -c -`. The copy and the chmod name the absolute path, but the hash check names `$@`, which is relative to the project root, while the shell is in `bench/ort-go`. On the M3 Max's first session (companion step 33, 2026-11-20) the copy succeeded and the check failed with `shasum: bench/vendor/ort/onnxruntime_arm64.dylib: No such file or directory`, stopping `make ort-go`. On the M2 Max the rule never ran after the check was added, because the file already existed. The Makefile has no `.DELETE_ON_ERROR`, so the unchecked file stays in place and a second `make ort-go` takes it as built; the user checked its hash by hand from the project root.

A second inconsistency, found in the same session: companion plan 2's step 33 lists `make foreign-unpack` before `make llamacpp-comparison`, while `bench/README.md` (step 7 of the second machine's set-up) and the Makefile comment above `foreign-unpack` require the clone first, because the clone refuses a directory that already holds the unpacked files. The orchestrator passed the plan's order to the user; the M3 Max session ran it in the README's order. The planner's amendment of steps 33, 35 and 37 takes the README's order.
---
**Filed by:** orchestrator, Kai Stalmann <ks@qantr.com>

Evidence: the user's terminal output on the M3 Max, 2026-11-20; `Makefile` lines 347–348; `bench/README.md` lines 146–147.

Acceptance: the hash check names `$(CURDIR)/$@` (or runs from the project root), a run of the rule on a tree without the file passes the check, and the Makefile either sets `.DELETE_ON_ERROR` or the rule removes the file when its check fails. `make bench-selftest` and `make ort-go` exit 0. To be taken up before step 35, the next session at the M3 Max.

Resolved: 2026-11-22, in companion step 34 — the rule's hash check names `$(CURDIR)/$@` and the rule removes the file on a failed check (`|| { rm -f $(CURDIR)/$@; exit 1; }`), chosen over a global `.DELETE_ON_ERROR`; shown on a tree without the file by step 34's Verification (`rm -f bench/vendor/ort/onnxruntime_arm64.dylib && make ort-go && test -f …`, exit 0, the file's SHA-256 the pin afterwards) and by a run with a wrong hash, which left no file. The plan's step 33 order was corrected in commit 829aafd.
