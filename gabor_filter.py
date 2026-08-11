"""
MATLAB gabor / imgaborfilt 스크립트와 동일한 역할의 Python 버전
"""

import os
import math

import cv2
import numpy as np
import matplotlib.pyplot as plt


def matlab_gabor_sigma(wavelength, bandwidth=1.0):
    """MATLAB gabor 기본 SpatialFrequencyBandwidth=1 에 대응하는 sigma."""
    # sigma = lambda / pi * sqrt(ln(2)/2) * (2^b + 1) / (2^b - 1)
    b = bandwidth
    return (
        wavelength
        / math.pi
        * math.sqrt(math.log(2) / 2)
        * (2**b + 1)
        / (2**b - 1)
    )


def apply_gabor_bank(image, wavelengths, orientations, gamma=0.5):
    """
    MATLAB imgaborfilt(I, gaborArray) 와 유사하게
    각 (wavelength, orientation) 조합의 magnitude 응답을 반환.

    Returns
    -------
    gabor_mag : ndarray, shape (H, W, N)
    params : list of (orientation_deg, wavelength)
    """
    image = image.astype(np.float32)
    h, w = image.shape
    n = len(wavelengths) * len(orientations)
    gabor_mag = np.zeros((h, w, n), dtype=np.float32)
    params = []

    idx = 0
    for wavelength in wavelengths:
        sigma = matlab_gabor_sigma(wavelength)
        # 커널 크기는 wavelength/sigma 에 맞춰 충분히 크게
        ksize = int(max(3, round(wavelength * 6)))
        if ksize % 2 == 0:
            ksize += 1

        for orientation in orientations:
            theta = np.deg2rad(orientation)
            kernel_real = cv2.getGaborKernel(
                (ksize, ksize),
                sigma,
                theta,
                wavelength,
                gamma,
                psi=0,
                ktype=cv2.CV_32F,
            )
            kernel_imag = cv2.getGaborKernel(
                (ksize, ksize),
                sigma,
                theta,
                wavelength,
                gamma,
                psi=np.pi / 2,
                ktype=cv2.CV_32F,
            )

            real = cv2.filter2D(image, cv2.CV_32F, kernel_real)
            imag = cv2.filter2D(image, cv2.CV_32F, kernel_imag)
            gabor_mag[:, :, idx] = cv2.magnitude(real, imag)
            params.append((orientation, wavelength))
            idx += 1

    return gabor_mag, params


def main():
    # I = imread('1.tif'); I = im2gray(I);
    image_path = "1.tif"
    I = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if I is None:
        raise FileNotFoundError(f"이미지를 읽을 수 없습니다: {image_path}")

    # I = imresize(I, 0.5)
    I = cv2.resize(I, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)

    save_directory = "filtered_images3"
    os.makedirs(save_directory, exist_ok=True)

    wavelengths = [8, 8.5, 9, 9.5, 10, 10.5, 11]
    orientations = list(range(0, 180, 5))  # 0, 5, ..., 175

    gabor_mag, params = apply_gabor_bank(I, wavelengths, orientations)
    n_filters = gabor_mag.shape[2]  # 7 * 36 = 252

    # figure; subplot(7,36,...)
    fig = plt.figure(figsize=(36, 7))
    for p in range(n_filters):
        ax = fig.add_subplot(7, 36, p + 1)
        scaled = 0.001 * gabor_mag[:, :, p]
        ax.imshow(scaled, cmap="gray")
        ax.set_axis_off()

        theta, lambda_ = params[p]
        ax.set_title(
            f"Orientation={int(theta)}, Wavelength={lambda_}",
            fontsize=4,
        )

        save_filename = f"filtered_image_{p + 1}.png"
        save_filepath = os.path.join(save_directory, save_filename)

        # MATLAB imwrite 와 같이 [0,1] float 를 8-bit 로 저장
        out = np.clip(scaled, 0.0, 1.0)
        out_u8 = (out * 255).astype(np.uint8)
        cv2.imwrite(save_filepath, out_u8)

    plt.tight_layout()
    plt.show()
    print(f"Saved {n_filters} images to '{save_directory}'")


if __name__ == "__main__":
    main()
