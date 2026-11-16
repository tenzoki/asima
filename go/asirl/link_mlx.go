//go:build asirl_mlx

// The link line of the experiment build (the cargo feature `mlx-experiment`,
// plan 261114-1033-plan-asirl-experiment-multilingual-e5-base-over-mlx-c.md,
// step 2). `make asirl-go FEATURES=mlx-experiment` builds the runner with
// `-tags asirl_mlx`, and this file then adds to the cgo line of asirl.go what
// that build of libasirl.a asks its consumers for: the four archives of the
// mlx-c build under bench/vendor/mlx-c/build, which runtime/build.rs links
// without bundling them into the library, and the framework and the library
// their undefined symbols need beyond Foundation, Metal and libobjc, which
// asirl.go names already. The archives are found through ${SRCDIR}, so the
// package builds from this repository as it lies; a build with the archives
// elsewhere sets CGO_LDFLAGS to its own -L and the same -l flags. The build
// tag is the only switch: a build without it links exactly what asirl.go
// names and nothing from bench/vendor/.
package asirl

/*
#cgo LDFLAGS: -L${SRCDIR}/../../bench/vendor/mlx-c/build -lmlxc -lmlx -ljaccl -lgguflib -framework Accelerate -lc++
*/
import "C"
