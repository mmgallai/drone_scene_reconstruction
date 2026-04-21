import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'drone_mission'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'),
            glob('launch/*.py')),
        (os.path.join('share', package_name, 'worlds'),
            glob('worlds/*.sdf')),
        (os.path.join('share', package_name, 'config'),
            glob('config/*.yaml')),
        (os.path.join('share', package_name, 'models', 'apriltag_board', 'materials'),
            glob('models/apriltag_board/materials/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='mgallai',
    maintainer_email='mgallai@todo.todo',
    description='Autonomous drone inspection and 3D reconstruction demo',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'mission_node = drone_mission.mission_node:main',
            'apriltag_detector = drone_mission.apriltag_detector:main',
            'image_capture = drone_mission.image_capture:main',
        ],
    },
)
