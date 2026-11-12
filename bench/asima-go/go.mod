// The timing runner of asima for the measurement harness. Its one
// requirement is the Go package of this repository, taken from the tree
// beside it; the runner uses that package and nothing else of the runtime.
module asima.local/bench/asima-go

go 1.26

require asima.local/go/asima v0.0.0

replace asima.local/go/asima => ../../go/asima
