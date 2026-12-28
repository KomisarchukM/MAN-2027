FROM public.ecr.aws/lambda/python:3.14

ARG LEPTONICA_VERSION=1.87.0
ARG TESSERACT_VERSION=5.5.5
ARG TESSDATA_VERSION=4.1.0

RUN set -eux; \
    dnf install -y \
        autoconf \
        automake \
        findutils \
        gcc \
        gcc-c++ \
        gzip \
        libjpeg-turbo-devel \
        libpng-devel \
        libtiff-devel \
        libtool \
        libwebp-devel \
        make \
        openjpeg2-devel \
        pkgconf-pkg-config \
        tar \
        zlib-devel; \
    curl -fsSL "https://github.com/DanBloomberg/leptonica/releases/download/${LEPTONICA_VERSION}/leptonica-${LEPTONICA_VERSION}.tar.gz" -o /tmp/leptonica.tar.gz; \
    tar -xzf /tmp/leptonica.tar.gz -C /tmp; \
    cd /tmp/leptonica-${LEPTONICA_VERSION}; \
    ./configure --prefix=/usr/local --disable-static; \
    make -j2; \
    make install; \
    curl -fsSL "https://github.com/tesseract-ocr/tesseract/archive/refs/tags/${TESSERACT_VERSION}.tar.gz" -o /tmp/tesseract.tar.gz; \
    tar -xzf /tmp/tesseract.tar.gz -C /tmp; \
    cd /tmp/tesseract-${TESSERACT_VERSION}; \
    PKG_CONFIG_PATH=/usr/local/lib/pkgconfig ./autogen.sh; \
    PKG_CONFIG_PATH=/usr/local/lib/pkgconfig ./configure --prefix=/usr/local --disable-static; \
    make -j2; \
    make install; \
    mkdir -p /usr/local/share/tessdata; \
    for lang in eng rus ukr; do \
        curl -fsSL "https://github.com/tesseract-ocr/tessdata_fast/raw/${TESSDATA_VERSION}/${lang}.traineddata" \
            -o "/usr/local/share/tessdata/${lang}.traineddata"; \
    done; \
    rm -rf /tmp/leptonica* /tmp/tesseract*; \
    dnf clean all

ENV TESSDATA_PREFIX=/usr/local/share/tessdata \
    TESSERACT_LANG=eng+rus+ukr \
    LD_LIBRARY_PATH=/usr/local/lib:${LD_LIBRARY_PATH} \
    OMP_THREAD_LIMIT=1

COPY backend/worker/requirements.txt ${LAMBDA_TASK_ROOT}/requirements.txt
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements.txt --target "${LAMBDA_TASK_ROOT}"

COPY backend/worker/*.py ${LAMBDA_TASK_ROOT}/

CMD ["handler.handler"]