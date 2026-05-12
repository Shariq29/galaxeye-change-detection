import segmentation_models_pytorch as smp


def build_model():

    model = smp.Unet(

        encoder_name="mobilenet_v2",

        encoder_weights="imagenet",

        in_channels=6,

        classes=1
    )

    return model