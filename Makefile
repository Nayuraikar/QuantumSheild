.PHONY: configure build test clean

configure:
	cmake -S . -B build -DQS_ENABLE_CUDA=ON -DBUILD_TESTING=ON

build: configure
	cmake --build build --parallel

test: build
	ctest --test-dir build --output-on-failure

clean:
	cmake -E rm -rf build
