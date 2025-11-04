import cv2
import numpy as np
import scipy.fftpack
import matplotlib.pyplot as plt

def embed_watermark_image(image, watermark_image):
    blocks = [image[i:i+8, j:j+8] for i in range(0, image.shape[0], 8) for j in range(0, image.shape[1], 8)]
    dct_blocks = [scipy.fftpack.dct(scipy.fftpack.dct(block.T, norm='ortho').T, norm='ortho') for block in blocks]
    
    watermark_bits = np.unpackbits(watermark_image.flatten())
    
    for i, bit in enumerate(watermark_bits):
        dct_blocks[i][0][0] = (dct_blocks[i][0][0] // 2 * 2) + bit
    
    idct_blocks = [scipy.fftpack.idct(scipy.fftpack.idct(block.T, norm='ortho').T, norm='ortho') for block in dct_blocks]
    watermarked_image = np.vstack([np.hstack(idct_blocks[i:i + image.shape[1] // 8]) for i in range(0, len(idct_blocks), image.shape[1] // 8)])
    return watermarked_image

def extract_watermark_image(watermarked_image, watermark_shape):
    blocks = [watermarked_image[i:i+8, j:j+8] for i in range(0, watermarked_image.shape[0], 8) for j in range(0, watermarked_image.shape[1], 8)]
    dct_blocks = [scipy.fftpack.dct(scipy.fftpack.dct(block.T, norm='ortho').T, norm='ortho') for block in blocks]
    
    watermark_bits = []
    for i in range(np.prod(watermark_shape) * 8):
        bit = int(dct_blocks[i][0][0] % 2)
        watermark_bits.append(bit)
    
    watermark_bytes = np.packbits(watermark_bits)
    watermark_image = watermark_bytes.reshape(watermark_shape)
    return watermark_image

def show_images(original_image, watermarked_image, watermark_image, extracted_watermark, attack_name):
    fig = plt.figure(figsize=(20, 5))

    fig.add_subplot(1, 4, 1)
    plt.imshow(original_image, cmap='gray')
    plt.axis('off')
    plt.title('Ảnh gốc')

    fig.add_subplot(1, 4, 2)
    plt.imshow(watermarked_image, cmap='gray')
    plt.axis('off')
    plt.title('Ảnh sau khi nhúng')

    fig.add_subplot(1, 4, 3)
    plt.imshow(watermark_image, cmap='gray')
    plt.axis('off')
    plt.title('Watermark gốc')

    fig.add_subplot(1, 4, 4)
    plt.imshow(extracted_watermark, cmap='gray')
    plt.axis('off')
    plt.title(f'Watermark sau {attack_name}')

    plt.suptitle(attack_name)
    return fig

# Đọc ảnh gốc và ảnh watermark
image = cv2.imread('high_key.jpg', cv2.IMREAD_GRAYSCALE)
watermark_image = cv2.imread('_copyright_small.bmp', cv2.IMREAD_GRAYSCALE)

# Nhúng ảnh watermark vào ảnh gốc
watermarked_image = embed_watermark_image(image, watermark_image)

figures = []

# Trường hợp không bị tấn công
extracted_watermark_no_attack = extract_watermark_image(watermarked_image, watermark_image.shape)
fig = show_images(image, watermarked_image, watermark_image, extracted_watermark_no_attack, 'Không tấn công')
figures.append(fig)

# Tấn công bằng nén JPEG
cv2.imwrite('watermarked_image_compressed.jpg', watermarked_image, [int(cv2.IMWRITE_JPEG_QUALITY), 50])
compressed_image = cv2.imread('watermarked_image_compressed.jpg', cv2.IMREAD_GRAYSCALE)
extracted_watermark_from_compressed = extract_watermark_image(compressed_image, watermark_image.shape)
fig = show_images(image, compressed_image, watermark_image, extracted_watermark_from_compressed, 'Tấn công nén JPEG')
figures.append(fig)

# Tấn công bằng thay đổi kích thước
resized_image = cv2.resize(watermarked_image, (image.shape[1] // 2, image.shape[0] // 2))
resized_image = cv2.resize(resized_image, (image.shape[1], image.shape[0]))
extracted_watermark_from_resized = extract_watermark_image(resized_image, watermark_image.shape)
fig = show_images(image, resized_image, watermark_image, extracted_watermark_from_resized, 'Thay đổi kích thước')
figures.append(fig)

# Tấn công bằng lọc Gaussian
gaussian_blurred_image = cv2.GaussianBlur(watermarked_image, (5, 5), 0)
extracted_watermark_from_blurred = extract_watermark_image(gaussian_blurred_image, watermark_image.shape)
fig = show_images(image, gaussian_blurred_image, watermark_image, extracted_watermark_from_blurred, 'Lọc Gaussian')
figures.append(fig)

# Tấn công bằng thêm nhiễu
noise = np.random.normal(0, 10, watermarked_image.shape)
noisy_image = watermarked_image + noise
extracted_watermark_from_noisy = extract_watermark_image(noisy_image, watermark_image.shape)
fig = show_images(image, noisy_image, watermark_image, extracted_watermark_from_noisy, 'Thêm nhiễu')
figures.append(fig)

# Hiển thị tất cả các figure cùng một lúc
plt.show()
