_This was a fun personal project to put my scraping/machine learning skills in practice. I'm using this wiki section to share my thought process. There were a few misconceptions and mental pitfalls I had. Hopefully this write-up will help someone else overcome those pitfalls or at the very least they will find the read interesting._

## The Problem

How to predict the favorite (the winning team) of a CS:GO match from the data that is available before the match. Figure out which data might be useful to train a classifier, which classifies the correct team as the winner.

## Which Features?

I picked hltv.org for mining the statistics, because the site is the most flexible and accessible. I decided that the features will revolve around the team players and which map is played, because these features are readily available before the match. For each player there would be four features - quantity of maps played, kill/death difference, kill/death radio and rating.

Since hltv.org is flexible enough to allow to filter by date, the player information was scraped from a period of three months leading to the match date. This way the data was accurate for the day the match took place.

## Scraping

First I wrote a scraper to get three years worth of match URLs and the date of the match. The statistics page was segmented by 50 matches per page, so I first generated a list of URLs:

> https://www.hltv.org/stats/matches?startDate=2015-01-19&endDate=2018-04-19&offset=50<br/>
> https://www.hltv.org/stats/matches?startDate=2015-01-19&endDate=2018-04-19&offset=100<br/>
> https://www.hltv.org/stats/matches?startDate=2015-01-19&endDate=2018-04-19&offset=150<br/>
> ...<br/>

For speed I used asyncio to asynchronously parse and retrieve multiple pages at once. I used a semaphore to not hammer the server too much. Then I parsed and scraped each URL with beatifulsoup until I had a little more than 34000 URLs like this:

> /stats/matches/mapstatsid/37902/cloud9-vs-optic?startDate=2015-01-19&endDate=2018-04-19,29/10/16<br/>
> /stats/matches/mapstatsid/37901/cloud9-vs-optic?startDate=2015-01-19&endDate=2018-04-19,29/10/16<br/>
> /stats/matches/mapstatsid/37905/anox-vs-vws?startDate=2015-01-19&endDate=2018-04-19,29/10/16<br/>
> /stats/matches/mapstatsid/37904/anox-vs-vws?startDate=2015-01-19&endDate=2018-04-19,29/10/16<br/>
> /stats/matches/mapstatsid/37903/anox-vs-vws?startDate=2015-01-19&endDate=2018-04-19,29/10/16<br/>
> ...<br/>

The second step was to iterate through the URLs and scrape both team players and the map, while keeping the match date. 