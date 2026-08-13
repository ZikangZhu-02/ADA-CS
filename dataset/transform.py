from torchvision import transforms
from PIL import Image
from .randaugment import RandAugment
from torchvision.transforms import (Resize, Compose, ToTensor, Normalize, CenterCrop, RandomCrop,
                                    RandomResizedCrop, RandomHorizontalFlip, Lambda)
from .randaugmentMC import RandAugmentMC

class ResizeImage():
    def __init__(self, size):
        if isinstance(size, int):
            self.size = (int(size), int(size))
        else:
            self.size = size

    def __call__(self, img):
        th, tw = self.size
        return img.resize((th, tw))


def build_transforms(cfg, domain='source', normalize=True):

    if cfg.DATASET.NAME == "digits":
        transform_name = cfg.DATASET.SOURCE_DOMAIN if domain == "source" else cfg.DATASET.TARGET_DOMAIN
        if transform_name == "minist":
            mean, std = 0.5, 0.5
            normalize_transform = Normalize((mean,), (std,)) \
                if normalize else Normalize((0,), (1,))
            train_transform = Compose([
                ToTensor(),
                normalize_transform
            ])
            test_transform = Compose([
                ToTensor(),
                normalize_transform
            ])
            transforms = {'train': train_transform, 'query': train_transform, 'test': test_transform}
        else:
            mean, std = 0.5, 0.5
            normalize_transform = Normalize((mean,), (std,)) \
                if normalize else Normalize((0,), (1,))
            RGB2Gray = Lambda(lambda x: x.convert('L'))
            train_transform = Compose([
                RGB2Gray,
                Resize((28, 28)),
                ToTensor(),
                normalize_transform
            ])
            test_transform = Compose([
                RGB2Gray,
                Resize((28, 28)),
                ToTensor(),
                normalize_transform
            ])
            transforms = {'train': train_transform, 'query': train_transform, 'test': test_transform}
    else:
        # train
        choices = cfg.DATASET.SOURCE_TRANSFORMS if domain=='source' else cfg.DATASET.TARGET_TRANSFORMS
        train_transform = build_transform(choices)
        # query
        choices = cfg.DATASET.QUERY_TRANSFORMS
        query_transform = build_transform(choices)
        # test
        choices = cfg.DATASET.TEST_TRANSFORMS
        test_transform = build_transform(choices)

        transforms = {'train':train_transform, 'query':query_transform, 'test':test_transform}

    return transforms

def build_transform(choices):
    transform = []
    if 'Resize' in choices:
        transform += [Resize((256, 256))]  # make sure resize to equal length and width

    if 'ResizeImage' in choices:
        transform += [ResizeImage(256)]

    if 'RandomHorizontalFlip' in choices:
        transform += [RandomHorizontalFlip(p=0.5)]

    if 'RandomCrop' in choices:
        transform += [RandomCrop(224)]

    if 'RandomResizedCrop' in choices:
        transform += [RandomResizedCrop(224)]

    if 'CenterCrop' in choices:
        transform += [CenterCrop(224)]


    transform += [ToTensor()]

    if 'Normalize' in choices:
        normalize = Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    transform += [normalize]

    return Compose(transform)


rand_transform = transforms.Compose([
    RandAugment(1, 2.0),
    transforms.Resize(256),
    transforms.RandomHorizontalFlip(0.5),
    transforms.RandomCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

rand_transform2 = transforms.Compose([
            ResizeImage(256),
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(224),
            RandAugmentMC(n=2, m=10),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])