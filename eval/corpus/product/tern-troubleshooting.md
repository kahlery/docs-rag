# Troubleshooting Tern and Perch
> Fictional sample document. Quillhaven Instruments and its products do not exist.

## Status light

| Light | Meaning |
| --- | --- |
| Green, one blink per minute | Normal operation |
| Blue, blinking | Ready to pair |
| Red, blinking | Paired with another gateway |
| Orange, steady | Battery below 10 percent |
| Purple, steady | Firmware update in progress, do not remove power |

## A sensor shows as offline

Harbor marks a sensor as offline after it has missed three readings in a row. Move the sensor closer to the gateway first. If it reconnects, the distance or an obstacle was the cause. Thick reinforced concrete usually halves the range; a second gateway is a better solution than a repeater, which we do not offer.

Readings taken while a sensor was offline stay in its memory and appear in Harbor after it reconnects. When the memory is full, the oldest readings are overwritten.

## Humidity is stuck at 100 percent

Water has condensed on the element. Move the sensor to a dry room for 24 hours. Do not use a hair dryer, since heat above 70 degrees destroys the element for good. If the value has not dropped after a day, the element has to be replaced.

## Error codes

- **E17**: the clock of the sensor is wrong. Pair it again; no readings are lost.
- **E23**: the carbon dioxide cell did not start. Restart the sensor by holding the button for six seconds. If the code returns, contact support for an exchange.
- **E31**: the firmware image has an invalid signature. Do not retry. Contact support, because the file may have been tampered with.
- **E42**: the gateway cannot reach Harbor. Check that port 8883 is open for outgoing traffic.
