CC = gcc
CFLAGS = -mavx2 -mfma -O2 -Wall

.PHONY: test clean

test: test_correctness
	./test_correctness

test_correctness: test_correctness.c
	$(CC) $(CFLAGS) -o $@ $< -lm

clean:
	rm -f test_correctness
