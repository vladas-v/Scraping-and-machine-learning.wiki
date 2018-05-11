## The Problem

How to predict the likely winner of a CS:GO match from the data that is available before the match. Scrape the data which is used to train a classifier, that classifies the correct team as the winner.

## Which Features?

I picked hltv.org for mining the statistics, because the site is the most flexible and accessible. I decided that the features will revolve around the team players and which map is played, because these features are readily available before the match. For each player there would be four features - quantity of maps played, kill/death difference, kill/death radio and rating.

Since hltv.org is flexible enough to allow to filter by date, the player information was scraped from a period of three months leading to the match date. This way the data was accurate for the day the match took place.

## Scraping and forming data

First I wrote a scraper to get three years worth of match URLs and the date of the match. The statistics page was segmented by 50 matches per page, so I first generated a list of URLs:

> https://www.hltv.org/stats/matches?startDate=2015-01-19&endDate=2018-04-19&offset=50<br/>
> https://www.hltv.org/stats/matches?startDate=2015-01-19&endDate=2018-04-19&offset=100<br/>
> https://www.hltv.org/stats/matches?startDate=2015-01-19&endDate=2018-04-19&offset=150<br/>
> ...<br/>

For speed I used asyncio to asynchronously parse and retrieve multiple pages at once. I used a semaphore to not hammer the server too much. Then I parsed and scraped each URL with beatifulsoup until I had a little more than 31000 URLs like this:

> /stats/matches/mapstatsid/37902/cloud9-vs-optic?startDate=2015-01-19&endDate=2018-04-19,29/10/16<br/>
> /stats/matches/mapstatsid/37901/cloud9-vs-optic?startDate=2015-01-19&endDate=2018-04-19,29/10/16<br/>
> /stats/matches/mapstatsid/37905/anox-vs-vws?startDate=2015-01-19&endDate=2018-04-19,29/10/16<br/>
> /stats/matches/mapstatsid/37904/anox-vs-vws?startDate=2015-01-19&endDate=2018-04-19,29/10/16<br/>
> /stats/matches/mapstatsid/37903/anox-vs-vws?startDate=2015-01-19&endDate=2018-04-19,29/10/16<br/>
> ...<br/>

The second step was to iterate through the URLs and scrape both team players, the map played and the winning team, while keeping the match date. Again I used asyncio for faster URL retrieval, except this time I coded the scraping of each page to be asynchronous as well. The dataset looked like this:

> mou,spaze,hooch,AdreN,Dosia,Hobbit,dastan,fitch,Ramz1k,keeN,Train,team-right,6/9/16<br/>
> NikkeZ,krudeN,InJect,animus,Kaotik,sonic,liazz,InfrequeNt,chuch,wizard,Mirage,team-right,6/9/16<br/>
> larsen,Maziaz,Bubski,domax,haste,SandeN,BERRY,mertz,rezex,holzt,Train,team-right,21/3/16<br/>

The third and final step. Knowing when the match took place it is possible to retrieve a three month statistic period of the players. To minimize the amount of URL fetching I created a set of dates, and used the set to retrieve and parse the html. This way I can parse one date and get the statistics of all players that played on that day.

In this part I also encountered some inconsistencies in the data. There were matches that had 11 players (five on one side and six on the other). I presume they made a substitution half-way. This didn't fit my model and there were very few of these cases so I completely dropped these examples from the dataset.

There was also a dilemma with the winning - team feature. There were a few tied matches. Since from the 30000+ examples only 18 were a tie, I decided to drop these also. I decided it would be detrimental to train three classifiers instead of one, when there are so few of these cases.

Finally I had a dataset that looked like this:

> 2,19,1.59,1.54,2,12,1.43,1.18,26,-25,0.95,0.93,2,22,1.76,1.53,2,-5,0.84,0.87,4,-28,0.65,0.68,4,-20,0.77,0.82,4,3,1.03,1.07,6,-31,0.72,0.76,4,1,1.01,0.97,Cache,team-left,28/3/16<br/>
> 2,22,1.76,1.53,26,-25,0.95,0.93,2,19,1.59,1.54,2,12,1.43,1.18,2,-5,0.84,0.87,4,3,1.03,1.07,4,1,1.01,0.97,4,-20,0.77,0.82,6,-31,0.72,0.76,4,-28,0.65,0.68,Mirage,team-left,28/3/16<br/>
> 46,101,1.13,1.08,51,182,1.22,1.14,40,69,1.11,1.04,53,-80,0.91,0.91,53,226,1.25,1.20,56,85,1.09,1.05,56,9,1.01,1.00,46,-24,0.97,0.96,58,10,1.01,0.99,58,6,1.01,0.99,Cobblestone,team-right,28/3/16<br/>

To break it down:<br/>
> **46,** _Team 1 Player 1 Maps Played_<br/>
> **101,** _Team 1 Player 1 Kill/Death Difference_<br/>
> **1.13,** _Team 1 Player 1 Kill/Death Ratio_<br/>
> **1.08** _Team 1 Player 1 Overall Rating_<br/>
> ...<br/>
> **Cobblestone,** _Map_<br/>
> **team-right,** _Winner_<br/>
> ...<br/>

The date was not needed anymore for training, but I left it in in case there was a need to cross-check some data.

The last changes made were to assign a number to each map like this:

`maps = {
    'Mirage': 1,
    'Nuke': 2,
    'Train': 3,
    'Dust2': 4,
    'Overpass': 5,
    'Cobblestone': 6,
    'Cache': 7,
    'Inferno': 8,
}`

And the same for the winning label:

`win_label = {'team-left': 0, 'team-right': 1}`

And now I was ready to start machine learning.

## The Algorithm and Data Preprocessing

![Neural Network Diagram](http://www.astroml.org/_images/fig_neural_network_1.png)

Artificial neural network is an interconnected group of nodes, similar to the network of neurons in a brain. In the example diagram above, each node represents an artificial neuron and an arrow represents a connection from the output of one neuron to the input of another.

I will be using the back propagation algorithm. I chose this type of algorithm because it was the most interesting to me and I wanted to get insight on how it works "under the hood". For this reason I implemented the artificial neural network in matlab.

Now first up, I needed to design the neural network. The input and output layers are pretty straightforward. There are 41 nodes for the input layer, because I have 41 features. There are two output nodes, because there can only be two possible outcomes, either one team wins or the other.

What about the hidden layer size? At first I chose, what appeared to be a logical amount, 20 hidden layer nodes.

After loading my dataset I made a few other preprocessing tasks. I split my data into a training set (25000), cross-validation set (3000) and test set (3289). Then I needed to change my winning labels from 0 and 1 to 1 and 2, because the output of my neural network is a vector of two variables. So it's easier later to transform a "2" winning label to [0;1].

Now since my dataset features have a varying scale (some are in single digits and some in thousands), I needed to normalize them. One way to do that is with standardization:

![Standardization](https://wikimedia.org/api/rest_v1/media/math/render/svg/b0aa2e7d203db1526c577192f2d9102b718eafd5)

Note: After applying the feature normalization on the training set I save the mean of the feature vector as mu and its standard deviation as sigma. This way I can apply the same exact re-scaling model on cross-validation and test sets.

## Training and Learning Curves

I will not delve too deep in this section, but I will mention some misconceptions I had at first, and how I solved them. After training for the first time I had an ok accuracy (~69%). At first I had one major question - "how do I know if my algorithm works correctly?".

The training model may suffer from high bias (underfitting) and high variance (overfitting). If the training model underfits the data, it generalizes too much and is not very accurate. If the training model overfits the data, it may be too accurate. In other words it may fit the training set with an overly complicated function, but do poorly with the test set it has never seen. In practice you can't have both low bias and low variance, and you have to find a sweet spot:

![Optimum model complexity](https://www.dataquest.io/blog/content/images/2017/12/biasvariance.png)

Here's where the learning curves come to aid. The learning curve shows how error changes as the training set size increases. We measure accuracy of the changing training set and the accuracy of the whole cross-validation set.

## Results and XGBoost

At this point I realized that neural network back propagation is a little overkill for this problem. And probably a logistic regression classifier would have sufficed. After extensive tweaking and tinkering I managed to achieve a 72% accuracy. I guess this comes down to the irreducible error.

To cross-check my results I tried to train a classifier with another algorithm - XGBoost for python. It's basically gradient boosting on steroids. Gradient boosting is a machine learning technique for regression and classification problems, which produces a prediction model in the form of an ensemble of weak prediction models, typically decision trees. It builds the model in a stage-wise fashion like other boosting methods do, and it generalizes them by allowing optimization of an arbitrary differentiable loss function.

With this algorithm I also get a ~70% accuracy.

I want to thank coursera.org and Andrew Ng for the machine learning course, which hooked me on all of this!