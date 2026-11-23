# EMS truth slice (diagnostic, not full doc)

Auto-extracted from 12_HOE_HET_NU_WERKT.md for retrieval-vs-behavior ablation.
Covers opening law, 6A / 300W eco rules, EV Boost / keep / zonder import.

# Hoe het EMS nu werkt

Stand van de code op 19 november 2026. Gewone eco stuurt de auto op de gemeten zon. §6 is die wet. Packwatt gaat niet naar de auto. Onder 6 A blijft een stilstaande auto uit. Een lopende auto stopt als de bekende zon onder 300 W zit, en een zelfstart stopt ook tussen 300 W en 6 A. Alleen een sessie die het EMS zelf op zon startte, mag dat gat kort laten overbruggen. Ze start niet op 6 A alleen omdat de som net boven de reserve zit. EV Boost zonder import ontlaadt de packs tot de ingestelde rest. De 6 A-netkeuze en de km-sessie blijven hun eigen wet. Dit document beschrijft wat het programma effectief doet. Oudere stukken (`docs/09_ECO_LAYER1.md`, `docs/10_P1_BLE_CONTROL.md`, `docs/ENERGY_OBJECTIVES_AND_INTENTS.md`, `docs/01_VISION.md`) beschrijven de bedoeling of een eerdere wet. Waar ze daarvan afwijken, geldt dit document voor het gedrag.

Het huis heeft een Smappee-meter, twee Marstek-packs op Auto, een Smappee EV Wall en een Tesla. Het EMS schrijft in de draaiende writer alleen naar de Tesla, via BLE. De muur blijft op 32 A. De packs worden gelezen en niet aangestuurd.

---

## 1. Wat er wel en niet gestuurd wordt

| Onderdeel | Lezen | Schrijven |
|---|---|---|
| Smappee grid en zon | elke cyclus | nee. De slider blijft op 32 A. Dit blijft de netmeting van de beslissing |
| HomeWizard P1 | elke seconde naar `logs/p1.jsonl`, ook tijdens het uitlezen van de andere agents. De dagcurve houdt één sample per beslissing | `ev-boost` jaagt op een verse P1, omhoog en omlaag. Zie §7. Is die meter ouder dan 15 s, dan geldt daar weer de oude formule. Gewone eco wacht 45 s bij een gewone import van minstens 200 W, en zakt meteen als die import groter is dan het packaanbod. Tussen de cycli door mag eco stoppen of zakken, niet stijgen. `p1.power` heet niet `grid.power` |
| Smappee EV op het consumption-kanaal | elke cyclus, samen met grid en zon | nee. Dit is de emmer van de beslissing |
| Smappee EV smart device | om de cyclus. Overdag dus 6 keer per uur | nee. Die call kiest geen ampère |
| Marstek SOC en laad-vlag | elke cyclus, packs 60 s uit elkaar | nee. Ze blijven op Auto. De temperatuur zit in hetzelfde antwoord en stuurt het EMS niet |
| Tesla BLE | 20 s tussen de cycli. Tijdens laden 15 s, het leesbudget. Na terugkomst, zolang de auto niet ingestoken is en niet slaapt, 3 s gedurende 15 minuten. De laadstandvraag in dat venster gaat hoogstens elke 15 s | ja, in `--write-tesla`: ampère, start, stop, wake. Het klep-bit kiest niets. De snelle vraag start op een SOC-daling of een latch die vastklikt |
| Tuya (zwembad, warmte) | overgeslagen in de writer | nee in de writer. De zwembadpomp schakelt via cron, verderop in dit document |
| SAJ-omvormer | elke 25 s een GET naar `status/status.php`, eigen thread, naar `logs/saj.jsonl`. Het adres volgt MAC `44:17:93:1a:bd:6d`; `192.168.0.180` is alleen het laatst geziene adres | nee. `saj.power` wordt niet `pv.power`. De beslissing blijft de Smappee-emmer volgen |
| Weer (Open-Meteo) | gelogd naast de dagcurve | kiest geen ampère |
| Voorspelling | elke cyclus berekend | kiest geen ampère |

Eén proces. Het startscript weigert een tweede `ems.main`. `@reboot` start dat script. Elke vijf minuten kijkt `scripts/ems-watch.sh` van buiten het proces: is `ems.main` weg, dan start hetzelfde script, hoogstens één keer per tien minuten. De telefoonpagina staat op poort 8088 via Tailscale. Komt dat adres later dan de start, dan opent de pagina in hetzelfde proces. De schrijver herstart daarvoor niet. Naast Control en Today staat Flows: de laatste zon, import of export, de SAJ, de packs, de auto, de zwembadpomp en de Daikins, elk met de leeftijd van zijn eigen log. De SAJ-rij is het vermogen van de omvormer. De zonne-rij erboven blijft de Smappee-emmer. ntfy-topic `powa` meldt kabel, start, stop, wake, een Tesla-schrijfactie, een km-sessie die onder de 2,5 kW-rem blijft, en een zwembadpomp die echt aan of uit gaat. Een pomp die blijft staan meldt niet. De eerste BLE-sample van een waarde meldt niet. Tussen 07:00 en 21:00 komt er één melding als `logs/daycurve.jsonl` langer stil ligt dan twee trage cycli, 30 minuten bij 900 seconden. Een gezonde rustochtend schrijft dat bestand om de 15 minuten, en dat is geen stilte. De melding komt terug pas als het bestand daarna weer beweegt en opnieuw zo lang stilvalt.

---

## 2. De cadansen

Er zijn meerdere cadansen, en twee gebeurtenissen die meteen beslissen. Ze lopen door elkaar.

De wacht wordt aan het eind van een cyclus gekozen, voor de cyclus erna. Een cyclus die 618 W zon ziet en zelf nog op de trage wacht was gestart, slaapt die 900 seconden nog uit. De cyclus daarna is 300 seconden.

```mermaid
flowchart TD
  boot[Start writer] --> loop[Hoofdlus]
  loop --> read[Lees agents]
  read --> m1[Marstek 1]
  m1 --> gap[60 s, Tesla elke 20 s]
  gap --> m2[Marstek 2 en volgende packs]
  m2 --> grid[Smappee grid en zon]
  grid --> evcall{Oneven cyclus?}
  evcall -->|ja| ev[Smappee EV-call]
  evcall -->|nee| skip[EV-call overslaan, 20 calls per uur]
  ev --> tesla[Tesla BLE]

---

## 6. Eco, de normale wet

Dit is de leidende beschrijving van gewone eco. `gradual: true` in `config/runtime.yml`. De beslissing staat in `gradual_view`. Elke eco-cyclus schrijft dezelfde view naar `logs/gradual_shadow.jsonl`. Die file stuurt niets apart aan. Een regel daar is geen bewijs dat de Tesla de opdracht kreeg. Dat staat in de writer-log als `write-tesla`, met de bevestiging erachter.

| | Boost en de P1-zone | Gewone eco |
|---|---|---|
| Meting voor de opdracht | zon uit de Smappee-emmer, plus een geschat packaanbod | zon uit de Smappee-emmer. Packwatt gaat er niet bij |
| Packmodel, een schatting uit SOC, geen gemeten watt | 0 W op 20%, 2500 W vanaf 30% | 0 W op 14%, 2500 W vanaf 24%, alleen om te zien of een import groter is dan dat aanbod |
| Import | P1 vanaf 200 W, 20 seconden, en alleen omlaag | P1 vanaf 200 W. Binnen het aanbod 45 seconden, dan één stap van 2 A. Groter dan het aanbod: meteen zakken |
| Starten | stilstaande auto eerst op 6 A, als de boostwet dat wil | sprong naar de zon vanaf 1580 W, verse P1, geen import. De snelle lus start niet |

Het doel is de gemeten zon, begrensd door de muur van 7400 W. Import gaat daar niet van af. Export wordt niet bij de zon opgeteld; ze bevestigt alleen dat het zondoel nog niet volledig in de auto zit. De 500 W huisbuffer gaat er niet af. Die buffer blijft alleen in `eco_running`, en die tak is de 6 A-netkeuze, niet de gewone eco-auto. Packwatt gaat er niet bij. Energie boven de reserve is geen start en geen verhoging. Alleen boost stuurt packenergie naar de auto.

Bruikbaar is de energie boven 14%, opgeteld, met 5120 Wh per pack als de naamplaat ontbreekt. De ondergrens is de actieve reserve min `reserve_floor_margin_kwh` (1 kWh), en nooit onder `reserve_floor_min_kwh` of onder 0 kWh. 0 kWh betekent die vloer boven 14%, niet een lege pack. Bij een reserve van 1 kWh is de ondergrens dus 0 kWh, tenzij het minimum hoger staat.

Een gewone import, vanaf 200 W en binnen wat de packs kunnen bieden, laat de auto 45 seconden staan zolang de zon minstens 6 A dekt. Dichter dan 0,5 kWh bij de ondergrens is die wacht 15 seconden. Daarna zakt ze één stap van 2 A, en de wacht begint opnieuw. De packs op Auto zijn de eerste regelaar voor een huispiek. Is de verse import groter dan de som van wat de packs bieden (0 W op 14%, 2500 W vanaf 24%, daartussen lineair), dan zakt ze meteen, zonder die wacht. Die importwacht komt ná de zonwet. Een stille P1 bewijst niet dat de auto op zon rijdt: de packs kunnen het tekort leveren terwijl de meter rond nul blijft. De zonwet kijkt naar de Smappee-zon. Een gewone wijziging wacht ook 45 seconden na de vorige. Een noodzak en de stop op de ondergrens wachten niet.

Bekende zon onder 300 W stopt een auto die trekt meteen. Reden `sun`. Exact 300 W telt nog als zon. Van 300 W tot onder 1380 W (6 A bij 230 V) krijgt alleen een sessie die het EMS zelf op zon heeft gezet de wacht hierboven, dezelfde `wait_s` van 45 of 15 seconden. `sun_under_s` is de verstreken tijd sinds de zon onder 6 A zakte. Komt de zon terug op 6 A, dan wordt die klok in dezelfde berekening gewist. Een zelfstart in die band stopt meteen, ook als de voorraad hoog is en de reserve laag. Na de wacht is de opdracht stoppen, niet op 6 A blijven. Een ontbrekende zonmeting is geen 0 W. Een emmer ouder dan 12 minuten verhoogt de auto niet en start haar niet. Een start vanaf de telefoon mag die emmer nog. Stoppen en zakken volgen de laatste zon. Een emmer ouder dan 30 minuten blijft de bestaande stale-sun-stop. De herstart na reden `sun` is de bestaande: 3 minuten uit en 3 minuten stabiele zon op minstens 1580 W. De hoofdlus, de BLE-rand en de snelle P1-lus lezen `gradual_view`. Zolang die herstart niet open is, sturen ze geen laadampère. De P1 mag bij echte import nog verlagen zolang de zon 6 A dekt. Ze heft een zon-stop niet op.

Op 31 oktober 2026 om 22:28 kwam de kabel erin bij ongeveer −1 W zon. De auto trok 1416 W. Bruikbaar was 6,76 kWh, de reserve van die dag 1,0 kWh, de vloer daardoor 0 kWh. De oude wet zag de import als een wolk en hield 6 A, omdat de voorraad boven de vloer zat. De packs werden daarmee de bron van de lading. De zonwet hierboven stopt dat meteen, vóór de importwacht.

De auto volgt de bruikbare voorraad, niet een vaste huiswatt. Boven de reserve neemt ze de zon. Daalt de voorraad toch, bijvoorbeeld omdat een wasmachine of de Daikin door de packs gaat en de meter rond nul blijft, dan gaat die gemeten daling van de zon af. Vanaf een halve kWh boven de ondergrens, bij een reserve van 8 kWh is dat 7,5 kWh, begint ze te remmen: eerst die daling, en daarna één ampère extra per 0,1 kWh dichter bij de ondergrens. Tussen die lijn en de ondergrens verhoogt ze niet. Stijgt de voorraad terug tot boven die halve kWh, dan komt de ampère per ampère terug, en alleen zolang de stijging doorgaat. Op of onder de ondergrens mag het doel onder 6 A. Dan stopt een auto die nog trekt, ook als de zon ruim boven 6 A zit, tot de voorraad weer boven de zachte lijn is. Een stilstaande auto start dan alleen als dat verlaagde doel nog 1580 W haalt. Een zon die twintig minuten daalt, telt voor de volgende tien minuten mee. Een wolk van een paar minuten niet. Dit kijkt elke beslissing. De eenmalige telefoonlatch blijft daarnaast bestaan. Een geplande vloervast uit §13 telt hier niet mee: nieuwe zon mag daar nog naar de auto.

Tot 30 oktober 2026 was die ruimte een vaste 1500 W, en alleen op of onder de ondergrens. Erboven volgde de auto de zon, min de gemeten daling als die minstens 300 W was. Op de vloer bleef ze minstens op 6 A zolang de zon 6 A dekte. Die 1500 W was een schatting van het huis van vóór de Daikin. Met de living erbij is dat huis groter, en de schatting bleef te klein. Op 30 oktober zakte de voorraad daardoor van 8,00 kWh om 13:37 naar 6,80 kWh om 15:02, terwijl de meter rond nul bleef en de zon met enkele honderden watt per uur daalde. Na een verlaging zette de wet de auto ook weer 2 A hoger. De band hierboven gebruikt de voorraad die de lus al meet. De Daikin, het fornuis en de volgende last zitten in die daling en hoeven het tempo niet te veranderen. Het tempo zelf is één ampère per 0,1 kWh onder de zachte lijn.

Op of onder de ondergrens, met zon onder 6 A, stopt een auto die nog trekt meteen. De trend van twaalf minuten is daar niet nodig. Die stop geldt ook als er import staat: de tak die anders op 6 A zou blijven bufferen komt daarna. Een auto die al uit staat, start in die situatie niet. Dekt de zon daarna 6 A plus 200 W, dan mag ze alsnog starten terwijl de packs naar de reserve klimmen, tenzij de telefoon-latch hieronder aan staat. De herstart na deze stop wacht 3 minuten uit en 3 minuten stabiele zon. De twaalf-minutentrend blijft alleen voor een auto die al uit staat op de ondergrens: dan wordt het een herstart-wacht, geen nieuwe pauze. Eén SOC-punt is die trend niet. Een punt boven de reserve wist de trend niet. Een zondip wist de verstrek

[...slice truncated for context budget...]


## Extra Boost / keep passages (for ablation)

Stand van de code op 19 november 2026. Gewone eco stuurt de auto op de gemeten zon. §6 is die wet. Packwatt gaat niet naar de auto. Onder 6 A blijft een stilstaande auto uit. Een lopende auto stopt als de bekende zon onder 300 W zit, en een zelfstart stopt ook tussen 300 W en 6 A. Alleen een sessie die het EMS zelf op zon startte, mag dat gat kort laten overbruggen. Ze start niet op 6 A alleen omdat de som net boven de reserve zit. EV Boost zonder import ontlaadt de packs tot de ingestelde rest. De 6 A-netkeuze en de km-sessie blijven hun eigen wet. Dit document beschrijft wat het programma effectief doet. Oudere stukken (`docs/09_ECO_LAYER1.md`, `docs/10_P1_BLE_CONTROL.md`, `docs/ENERGY_OBJECTIVES_AND_INTENTS.md`, `docs/01_VISION.md`) beschrijven de bedoeling of een eerdere wet. Waar ze daarvan afwijken, geldt dit document voor het gedrag.

Alleen EV Boost zonder import gebruikt deze zone. Eco niet. Eco houdt bij een gewone wolk de huidige ampère ongeveer 45 seconden, en zakt daarna één stap. Die regel staat in §6. De 6 A-netkeuze, de km-sessie en EV Boost mét import blijven op hun eigen wet: die sessies willen het net. Zonder verse `p1.power`, ouder dan 15 seconden of helemaal afwezig, blijft de emmer van vijf minuten de enige netmeting. De zone heet niet `effective_zone`. Dat getal is een oude SOC-band en kiest geen ampère.

| Knop | Id | Wat ze doet |
|---|---|---|
| EV Boost, no import | `ev-boost` | Verse P1: opening uit packs, zon en huis, daarna exportpiek, stille peiling en de import die na het uitzwenken blijft. Vloer 6 A, plafond 31 A. Oude P1: de formule in §7. Geen geplande import |
| nog eens op de actieve boost | wordt `eco` | Terug naar de zonwet |
| EV Boost, import allowed | `ev-boost-import` | Packs plus net, import onder 2500 W |
| nog eens | wordt `eco` | |
| Allow import over 2.5 kW | formulier stuurt `ev-boost-peak` | Altijd zichtbaar, rode tekst, bij de km-velden. Op eco zet ze `peak_override` in `band.json` en blijft het profiel eco. De km-sessie mag dan over 2500 W, nog begrensd op het kW van de pagina. Nog eens tikken zet de rem terug. Een gewone opslag laat die keuze staan. Tijdens import-boost wordt het profiel `ev-boost-peak`: muur, rem uit. Vanuit die stand zet nog eens tikken `ev-boost-import` terug. Aanzetten stuurt ntfy |
| kabel eruit | wordt `eco` | Boost, import-boost en peak vallen terug. Een slapende auto met `cable=None` telt niet als uit |

`solar-direct` staat niet meer op de pagina. Een oud profielbestand met die naam wordt bij het lezen `eco`. De live wetten zijn eco, EV Boost zonder import en EV Boost met import. De rode knop zet alleen de 2,5 kW-rem af, en die rem staat standaard aan. `ev-boost-peak` is die knop tijdens import-boost, geen vierde wet op de pagina. Een andere naam weigert te starten, vóór de hardware, en een lopende lus stuurt dan niets. Het bestand blijft staan.

---
## 7. EV Boost, no import

De opening gaat alleen uit als elke pack een SOC heeft die jonger is dan 30 minuten, geen pack op of onder 20 % zit, en de bruikbare energie boven `boost_keep_kwh` zit. Een keep van 0 is geen extra grens boven die 20 %. Een ontbrekende SOC verhoogt niet en opent niet.

- Zolang de vorige opdracht niet in de watt zichtbaar is, gaat er geen nieuwe opdracht uit.
- Een pack op of onder 20 %, of bruikbare energie op of onder `boost_keep_kwh`: niet openen, niet peilen en niet verhogen. Trekt de auto meer dan de zon, dan zakt ze naar die zon. Zon onder 6 A stopt haar, ook als de meter stil is. Die stop wacht niet op extra zon. 20 % is nog geen gemeten omvormerstop. Het is de testgrens tot de logs tonen waar een pack echt afhaakt.
- Een ontbrekende of te oude SOC: niet openen, niet peilen en niet verhogen. Zakken bij import die twintig seconden na het uitzwenken blijft, mag wel.
- Een P1 ouder dan 15 seconden: deze jacht stuurt niets. De formule hieronder is dan de enige beslisser. Ze sturen nooit tegelijk.
- Daartussen, korter dan 45 seconden stil en geen ongebruikte exportpiek: blijven staan. Het log zegt `meter inside the band`.

Daarbovenop staat een eigen kWh-grens, `boost_keep_kwh`, los van de eco-reserve. Boost mag pack-energie naar de auto sturen tot de som boven 14% op die grens zit. Daarna blijft de auto op de zon en dalen de packs niet verder. Dicht bij de grens wordt het packvermogen zo geknepen dat de lopende cyclus er niet doorheen zakt. Die horizon is de echte wacht: 300 seconden zolang de auto trekt of de zon minstens 300 W is, anders 900 seconden. Een grens van 0 is geen extra keep boven de 20%-vloer. Het is niet nul bruikbare energie: elke pack stopt haar aanbod nog steeds op ongeveer 20%, ongeveer 0,3 kWh boven 14%. De eco-reserve van 1 kWh blijft dan gewoon staan voor als de kabel eruit gaat. De watt-rekening staat in `boost_target_w`. De 1500 W heet daar `battery_power_margin_w`: vermogen, geen kWh. In `config/runtime.yml` heet de sleutel `boost_power_margin_w`. Een oud bestand met `house_margin_min_w` wordt nog gelezen.

```mermaid
flowchart TD
  a[Packs met SOC] --> kwh{Som boven 14% boven de boost-keep?}
  kwh -->|nee| sunonly[Alleen de hele zon. Packs blijven]
  kwh -->|ja, dicht bij de keep| ease[Packvermogen zo dat dit vak de keep niet kruist]
  kwh -->|ja| b[Per pack: 0 W op 20%, 2500 W op 30%]
  ease --> b
  b --> c[Som min 1500 W]
  c --> d[Plus 75% van de zon, of de hele zon als een volle pack dat alleen al dekt]
  sunonly --> e
  d --> e{Zelfde 5-minutenemmer en doel hoger dan vorige opdracht?}
  e -->|ja| f[Niet omhoog in dit vak]
  e -->|nee| g{Import boven 50 W, en vorig ander vak importeerde ook, en auto trekt?}
  g -->|ja| h[Trek alleen die import van het doel]
  g -->|nee| i[Eerste importvak blijft bij de packs]
  f -->

[...truncated...]
