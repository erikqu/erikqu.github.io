The homepage is static. Edit the copy in ../index.html and styles in ../css/home.css.
After changing the React components, run npm ci and npm run build from this directory.
Commit the generated ../assets/home/ui.js and ../assets/home/rare.css with the source.

The folder, grid reveal, animated counter, GitHub activity (calendar.tsx), and utils
come from https://github.com/swamimalode07/rare-ui/tree/main/components/ui
with local imports and a date range for the GitHub activity heading.
The calendar uses a local snapshot and requests updated public contribution data
from github-contributions-api.jogruber.de. Social icons are from Simple Icons.
