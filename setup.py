from setuptools import setup, find_packages

setup(
    name='OSC_Reader',  # Updated package name
    version='0.3.1',
    packages=find_packages(),
    author='David Beckwitt',
    author_email='david.beckwitt@gmail.com',
    description='A Python toolkit for Rigaku .osc and other common 2D detector image formats',
    long_description=open('README.md').read(),
    long_description_content_type='text/markdown',
    license='GPL-3.0-only',
    keywords=['RAXIS', 'Rigaku', 'image processing', 'OSC conversion'],
    url='https://github.com/DVBeckwitt/OSC_Reader',
    install_requires=[
        'numpy>=1.18.0',
        'numba>=0.59.0',
        'tifffile>=2020.9.3',
        'fabio',
        'docopt>=0.6.2',
        'logbook>=1.5.3',
        'opencv-python>=4.0.0',
        'pyqtgraph>=0.14.0',
        'pyside6>=6.5.0',
    ],
    classifiers=[
        'Development Status :: 3 - Alpha',
        'Intended Audience :: Science/Research',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Programming Language :: Python :: 3.12',
        'Programming Language :: Python :: 3.13',
        'Topic :: Scientific/Engineering :: Image Processing',
    ],
    python_requires='>=3.10',
    include_package_data=True,  # Ensures non-code files are included
    zip_safe=False
)
