from PIL import Image
import os

def image2gif(image_dir, video_path, fps=5, loop=0, resize=None, quality=85):   
     
    image_names = os.listdir(image_dir)
    image_names.sort(key=lambda x: os.path.basename(x))
    
    frames = []
    for image_name in image_names:
        img_path = os.path.join(image_dir, image_name)
        with Image.open(img_path) as img:
            if resize:
                img = img.resize(resize, Image.Resampling.LANCZOS)
            if img.mode not in ('RGB', 'L'):
                img = img.convert('RGB')
            
            frames.append(img) 
            print('Writing ', image_name, ' Done!')
            
    duration = int(1000 / fps)

    frames[0].save(
        video_path,
        format='GIF',
        append_images=frames[1:],
        save_all=True,
        duration=duration,
        loop=loop,
        optimize=True
    )
    
    print(f"Converting completed!")


image_dir = 'E:/Research/Project/Flux_emergence_of_bipolars_by_SDO/RESULT/HMI_field/Doppler/distrib/'
video_path = 'E:/Research/Project/Flux_emergence_of_bipolars_by_SDO/RESULT/HMI_field/Doppler/HMI_Doppler.gif'

image2gif(image_dir=image_dir, video_path=video_path, fps=15, loop=0, resize=(500, 200))