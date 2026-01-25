FROM swift:5.9-focal

WORKDIR /app

RUN apt-get update && apt-get install -y \
    git \
    && rm -rf /var/lib/apt/lists/*

RUN git clone https://github.com/jamesrochabrun/SwiftOpenAIMCP.git /app/SwiftOpenAIMCP || true

WORKDIR /app/SwiftOpenAIMCP

RUN swift build -c release

CMD ["swift", "run", "-c", "release", "SwiftOpenAIMCP"]
