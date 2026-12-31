# RAW Voice Assistant

Local voice-driven coding assistant. Installation, optional voice setup, and run commands are in [SETUP.md](SETUP.md). Copy the blank .env.example to an ignored .env only if you need local credentials. Keep personal workspaces, session databases and audit logs on your machine.

## License

Original project code is available under the [MIT License](LICENSE). Third-party components retain their respective licenses.

The public package includes the training script. To use the custom Hey RAW phrase, generate scripts/hey_raw.onnx locally following SETUP.md. Without it the detector uses its configured built-in fallback.
