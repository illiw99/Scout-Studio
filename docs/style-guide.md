# Scout Studio desktop style guide

Scout Studio is a native Qt workspace for cutting game footage. A coach should
be able to see **which game is open, what to do next, and what will be exported**
without opening settings. Keep the footage larger than any supporting panel.

## Screen hierarchy

| View | What leads | Supporting information |
| --- | --- | --- |
| First detection | **Set up play detection** | Explain the download, show progress, and offer offline review. After failure, keep the reason, retry and offline choices visible. |
| Empty library | **Import game** | Describe folder import and what happens to originals. Keep advanced copy/import commands in Library. |
| Field setup | Camera selector, reference image, **Save field** | Show camera count, duration and saved fields. Guide the next action: add corners, save, switch file or **Find plays**. |
| Review & export | Video, transport and timeline | Put the plays and clip settings to the right. Keep **Export clips** beside the timeline controls. Hide setup metrics. |
| Export dialog | Clip count and format | Show extra time before and after each play, the first resulting filename, destination, then confirmation. |
| Queue | Current state and progress | Keep job history above the log. Hiding the queue is not cancellation. |

Name the action the user can take now. Prefer “Save field to keep your changes”
to “Not ready”. When a profile needs no field, do not block detection on field
setup. A saved review is for editing, not a prompt to run detection again.

## Color and contrast

[theme.py](../scout/desktop/theme.py) owns the palette and widget stylesheet.
Use its active colors when painting custom controls, including when a user
switches themes with a dialog open.

| Role | Dark | Light | Use |
| --- | --- | --- | --- |
| Background | `#10141D` | `#F4F6FB` | Main canvas around the workspace |
| Surface | `#191F2C` | `#FFFFFF` | Library, inspector, timeline and menus |
| Raised | `#252E40` | `#E9EEF8` | Secondary controls and timeline track |
| Text / muted | `#F1F4FB` / `#B0BCD0` | `#142039` / `#52617A` | Headings and content / help and metadata |
| Primary / label | `#B4C5FF` / `#101C43` | `#354FA8` / `#FFFFFF` | Main action within a task |
| Accent / selected | `#BAC8FF` / `#29375A` | `#33499E` / `#DFE7FF` | Selected list text / fill |
| Focus | `#91AAFF` | `#465FB7` | Keyboard outline and active tab border |
| Cursor | `#FFCF56` | `#926000` | Playhead and temporary range |
| Danger | `#FFAAA6` | `#A52626` | Validation and destructive actions, with explicit text |

Aim for at least 4.5:1 for normal text. Do not rely on hue alone. The selected
play has solid accent fill, contrasting text and edge handles. Dashed, hatched
regions are export padding, not saved play boundaries. Use a dark underlay and
a light stroke over footage so the field stays legible against grass and white
lines in either theme. Keep video letterboxing black.

## Type and layout

- Size small dialogs to the wrapped text and controls, not a single hard-coded
  height. Recalculate when validation or retry messages appear. Keep a scroll
  fallback for large fonts and short screens. The editor and player stay resizable.
- Put percentages, elapsed time and estimates outside progress tracks. Test the
  longest button wording and two-line messages at 100%, 150% and 200% scaling.
- Use the application sans-serif stack. Use 22 px bold for the active title,
  18 px for brand and summary values, 13 px for controls and body copy, and
  11–12 px for compact labels, time and contextual help. Use monospace for logs.
- Use sentence case for actions. Reserve short uppercase labels for section
  headings. Put units in the input, not in placeholder text.
- Group related controls with 6–8 px gaps. Use 14 px outer workspace margins
  horizontally, 18–24 px for roomy dialog interiors and 7–8 px control radii.
  Do not add a separate card around each instruction.
- At 980 × 620, keep transport, clip settings and confirmation actions reachable.
  Align the two tabs above their page-specific controls. Wrap the seek bar
  and clock below playback controls when space is tight. Keep errors outside
  scrollable forms. Give extra width to video, not the inspector. Preserve aspect ratio. Elide long
  names in lists and make their full text available on hover.
- Use the existing [icon set](../scout/desktop/icons.py) and
  [form controls](../scout/desktop/form_controls.py). Give icon buttons a verb-led
  tooltip and accessible name. Keep timing fields visibly labelled.

## Interaction checks

1. Start with an empty temporary library. Use the keyboard to import a folder,
   refresh an empty game and clear a search without losing the selection.
2. Draw and edit a field. Check the unsaved state, point removal and save prompt.
   Switch cameras and verify that the next instruction follows the selected file.
3. Preview a play, drag both edges, create a range with Shift + drag and undo it.
   Confirm that typing in a filename does not trigger playback shortcuts.
4. Try an invalid filename pattern, then a valid one. Check the first filename,
   padding preview, cancel behavior and destination without changing saved cuts.
5. Check light and dark modes at minimum and wide sizes. Test keyboard focus,
   queue docking, playback and pop-out on a native desktop. Offscreen checks
   alone cannot establish video or audio behavior.
