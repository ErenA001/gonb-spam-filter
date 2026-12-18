// Command gonb is a dependency-free Naive Bayes text classifier.
//
// All logic lives in internal/cli so that it can be tested without
// spawning a process; main only wires the process streams to it.
package main

import (
	"os"

	"github.com/ErenA001/gonb-spam-filter/internal/cli"
)

func main() {
	os.Exit(cli.Run(os.Args[1:], os.Stdin, os.Stdout, os.Stderr))
}
