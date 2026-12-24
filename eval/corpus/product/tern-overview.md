# Tern sensors: overview
> Fictional sample document. Quillhaven Instruments and its products do not exist.

Tern is a family of battery-powered air quality sensors for greenhouses, museums and laboratories. The sensors send their readings by radio to a Perch gateway, which forwards them to the Harbor cloud service.

## Models

| | Tern 2 | Tern 3 |
| --- | --- | --- |
| Measures | Temperature, humidity | Temperature, humidity, carbon dioxide |
| Battery | 2 AA cells, about 3 years | 1 built-in lithium cell, about 5 years |
| Enclosure | IP54 | IP67 |
| Radio range indoors | 40 m | 90 m |
| Internal memory | 4,000 readings | 20,000 readings |

Tern 2 is still sold for existing installations. New projects should use Tern 3.

## Accuracy

Tern 3 measures temperature to within 0.2 degrees Celsius between 0 and 50 degrees, and relative humidity to within 1.8 percent. The carbon dioxide reading is accurate to 40 ppm plus 3 percent of the value.

Tern 2 is accurate to 0.5 degrees Celsius and 3 percent relative humidity.

## Measuring interval

Both models take a reading every ten minutes by default. The interval can be set between one minute and twelve hours in Harbor. An interval of one minute shortens the life of a Tern 3 battery to roughly fourteen months.

## Perch gateway

One Perch gateway serves up to 60 sensors. It connects by Ethernet or Wi-Fi and has a slot for a SIM card as a fallback. During an internet outage the gateway stores readings for 72 hours and uploads them when the connection returns.
