# Cyberwave workflows

Copies of the workflows Soniq uses in Cyberwave, so you can read them without an account. Changing a file here doesn't change Cyberwave.

- **soniq-close-up.json:** first backup for describing the picture in an alert. It gets the same picture you see and saves it to Captures with the description.
- **soniq-look.json:** last backup. It takes its own wider picture with the rover's front camera and describes that.

Soniq asks the camera model directly first, and only uses these if that fails. The driving and listening are in `soniq-program/`.

The other files are from early versions and aren't used anymore.
