/** One picture of the desktop window: a step of an image, or a shot of the microscope. */
export type Step = { id: string; label: string; text: string; file: string; thumb: string; width: number; height: number }

export type View = {
  steps: Step[]
  show: string
  name: string
  path: string
  simulated: boolean
  /** The numbers are guesses of the model, not metadata. */
  estimates: boolean
  numbers: [string, string][]
  aligned?: boolean
  /** The image in 3 x 3 pictures; pressing one crops to its box (px). Empty if the parts would be too small. */
  tiles?: { file: string; x: number; y: number; width: number; height: number }[]
  /** Atoms can be seen, so a 3D structure can be built. */
  crystal?: boolean
  /** For a 3D structure: which part of the image it shows, and a doubt about the material. */
  spot?: string
  doubt?: string
  /** For a crop: the image it was cut from. */
  whole?: View
}

export type Tab = 'image' | 'scope' | 'model'

/** Images found in the folder of the session. */
export type Folder = { images: string[]; demo: string }

/** What the server writes to live.json after every step. */
export type Live = {
  version: number
  busy: string | null
  title: string
  note: string
  simulated: boolean
  page: string | null
  panels: { file: string; width: number; height: number }[]
  numbers: [string, string][]
  knobs: [string, string][]
  history: { remaining: number; flat_mrad: number }[]
  log: { time: string; text: string }[]
  active: Tab | null
  /** Counts the results, so that a new one brings its own step to the front. */
  shown: number
  image: View | null
  scope: View | null
  model?: View | null
}

declare module 'claude-code' {
  interface PluginState {
    omnimic: { path: Shaped<string>; live: Shaped<Live | null>
      chosen: Shaped<{ tab?: Tab; step?: string; isWhole?: boolean; isCropping?: boolean; turn?: number }>
      asked: Shaped<string>
      folder: Shaped<Folder>
    }
  }
}
