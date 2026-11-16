// The timing runner of asirl for the measurement harness. Its one
// requirement is the Go package of this repository, taken from the tree
// beside it; the runner uses that package and nothing else of the runtime.
module asirl.local/bench/asirl-go

go 1.26

require asirl.local/go/asirl v0.0.0

replace asirl.local/go/asirl => ../../go/asirl
