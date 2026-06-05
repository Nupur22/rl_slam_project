import os
from setuptools import find_packages, setup

package_name = 'onnx_nav_pkg'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'model'), ['model/ppo_nav_robot.onnx','model/ppo_nav_robot.onnx.data']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='nupur22',
    maintainer_email='nupurangane@gmail.com',
    description='Autonomous navigation using PPO Reinforcement Learning and ONNX inference.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'onnx_node = onnx_nav_pkg.onnx_node:main'
        ],
    },
)
