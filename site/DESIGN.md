# Local AI Bench
English hardware reference for people making memory and performance decisions. The homepage pairs the device selector with a segmented memory meter whose cells encode the share of accelerator memory in use.

## Visual system
The source of truth is src/styles/global.css. Porcelain #f4f6fb holds the page. Ink #182443 anchors text and the result instrument. Cobalt #374fc3 identifies actions. Mint #8aebc6 distinguishes weights in the meter, and apricot #ffc68d represents cache. DM Sans carries interface text, Barlow Condensed sets the main headline, and system monospace aligns units and technical labels.

## Layout
Use one centered shell and responsive grids. Put controls and the active result side by side on wide screens, stacked on narrow ones. Preserve semantic tables inside overflow regions. Technical values carry a text status and units. The calculator uses the same data engine on the homepage and calculator page.
