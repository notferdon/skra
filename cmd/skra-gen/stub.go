//go:build !native

package main

import (
	"fmt"
	"os"
)

func main() {
	fmt.Fprintln(os.Stderr, "skra-gen requires a native build: see README.md (Build and Run); set LLAMA_SRC, LLAMA_LIB, SKRA_MODEL_PATH and build with -tags native")
	os.Exit(2)
}
