from setuptools import find_packages, setup

package_name = 'sar_coverage_planner'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Research Team',
    maintainer_email='research@university.edu',
    description='Warm-start replanning (WS-R) and coarse-to-fine DE (CFDE) for multi-UAV search-and-rescue coverage',
    license='MIT',
    tests_require=['pytest'],
)
