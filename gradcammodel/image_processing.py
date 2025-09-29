import PIL
import numpy as np
import requests

def get_processed_img(url):
    # Open the image using the URL
    response = requests.get(url, stream=True)
    response.raw.decode_content = True
    img_from_url = PIL.Image.open(response.raw)
    
    # Adjust the image dimensions to a standard size.
    new_image = img_from_url.resize((224, 224))
    
    # Transform the image into a NumPy array.
    processed_image = np.asarray(new_image)
    
    # Normalise pixel values if necessary
    if processed_image.max() > 1:
        processed_image = processed_image / 255
    
    # Add a batch dimension
    image = np.expand_dims(processed_image, axis=0)
    
    return image