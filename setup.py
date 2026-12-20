from setuptools import find_packages, setup

setup(
    name="mind",
    version="0.1.0",
    description="MIND: Multi-Scale Intent Diffusion for Text-Driven Physics-Based Humanoid Control",
    packages=find_packages(include=["mind", "mind.*", "intent_vae", "intent_vae.*"]),
    python_requires=">=3.8",
)
