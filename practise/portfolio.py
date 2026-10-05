from trade import Trade
from position import Position
class Portfolio:

    def __init__(self):
        self.positions={}


    def add_trade(self,trade):
        if trade.symbol not in self.positions:
            self.positions[trade.symbol] = Position(trade.symbol) #in my head what stopped me from adding apply trade is that we built it to add or substract from already existing trades
        self.positions[trade.symbol].apply_trade(Trade(trade.symbol,trade.quantity,trade.price)) #this will handle both quantity and price and it doesn't return anything it updates the values inplace so no need to affect it

        return self.positions
