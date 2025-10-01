"""
MarketSense ML Service v3 - Complete Working Version
Proper financial time series modeling with real news API integration
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
import requests
from datetime import datetime, timedelta
import logging
import warnings
from textblob import TextBlob
import os

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)

class FinancialSentimentAnalyzer:
    """Financial sentiment analyzer with real API integration"""
    
    def __init__(self):
        self.financial_terms = {
            'earnings': {'weight': 3, 'type': 'neutral'},
            'beat': {'weight': 2, 'type': 'positive'},
            'miss': {'weight': 2, 'type': 'negative'},
            'guidance': {'weight': 2, 'type': 'neutral'},
            'upgrade': {'weight': 1.5, 'type': 'positive'},
            'downgrade': {'weight': 1.5, 'type': 'negative'},
            'growth': {'weight': 1, 'type': 'positive'},
            'decline': {'weight': 1, 'type': 'negative'},
            'strong': {'weight': 1, 'type': 'positive'},
            'weak': {'weight': 1, 'type': 'negative'},
            'bullish': {'weight': 0.8, 'type': 'positive'},
            'bearish': {'weight': 0.8, 'type': 'negative'},
        }
        logger.info("Financial sentiment analyzer initialized")
    
    def get_news_multi_source_real_apis(self, symbol, days_back=7):
        """Get news from multiple real APIs"""
        all_headlines = []
        
        # Source 1: Yahoo Finance
        try:
            ticker = yf.Ticker(symbol)
            news = ticker.news
            if news:
                cutoff_date = datetime.now() - timedelta(days=days_back)
                for article in news[:10]:
                    try:
                        pub_time = article.get('providerPublishTime', 0)
                        if pub_time:
                            article_date = datetime.fromtimestamp(pub_time)
                            if article_date >= cutoff_date:
                                all_headlines.append({
                                    'title': article.get('title', ''),
                                    'date': article_date,
                                    'source': article.get('publisher', 'Yahoo Finance'),
                                    'type': 'yahoo_finance'
                                })
                    except Exception:
                        continue
                logger.info(f"Yahoo Finance: {len(all_headlines)} articles for {symbol}")
        except Exception as e:
            logger.warning(f"Yahoo Finance failed: {e}")
        
        # Source 2: Alpha Vantage News API
        try:
            alpha_vantage_key = os.getenv('ALPHA_VANTAGE_API_KEY')
            if alpha_vantage_key:
                url = "https://www.alphavantage.co/query"
                params = {
                    'function': 'NEWS_SENTIMENT',
                    'tickers': symbol,
                    'apikey': alpha_vantage_key,
                    'limit': 20,
                    'time_from': (datetime.now() - timedelta(days=days_back)).strftime('%Y%m%dT%H%M')
                }
                
                response = requests.get(url, params=params, timeout=10)
                if response.status_code == 200:
                    data = response.json()
                    if 'feed' in data:
                        for article in data['feed'][:15]:
                            try:
                                date_str = article.get('time_published', '')
                                if date_str:
                                    article_date = datetime.strptime(date_str, '%Y%m%dT%H%M%S')
                                    if article_date >= datetime.now() - timedelta(days=days_back):
                                        all_headlines.append({
                                            'title': article.get('title', ''),
                                            'date': article_date,
                                            'source': article.get('source', 'Alpha Vantage'),
                                            'sentiment_score': article.get('overall_sentiment_score', 0),
                                            'type': 'alpha_vantage'
                                        })
                            except Exception:
                                continue
                        logger.info(f"Alpha Vantage: Added articles")
        except Exception as e:
            logger.warning(f"Alpha Vantage failed: {e}")
        
        # Source 3: Finnhub News
        try:
            finnhub_key = os.getenv('FINNHUB_API_KEY')
            if finnhub_key:
                from_date = (datetime.now() - timedelta(days=days_back)).strftime('%Y-%m-%d')
                to_date = datetime.now().strftime('%Y-%m-%d')
                
                url = "https://finnhub.io/api/v1/company-news"
                params = {
                    'symbol': symbol,
                    'from': from_date,
                    'to': to_date,
                    'token': finnhub_key
                }
                
                response = requests.get(url, params=params, timeout=10)
                if response.status_code == 200:
                    data = response.json()
                    if isinstance(data, list):
                        for article in data[:10]:
                            try:
                                timestamp = article.get('datetime', 0)
                                if timestamp:
                                    article_date = datetime.fromtimestamp(timestamp)
                                    all_headlines.append({
                                        'title': article.get('headline', ''),
                                        'date': article_date,
                                        'source': 'Finnhub',
                                        'type': 'finnhub'
                                    })
                            except Exception:
                                continue
                        logger.info(f"Finnhub: Added articles")
        except Exception as e:
            logger.warning(f"Finnhub failed: {e}")
        
        # Remove duplicates and sort by date
        unique_headlines = []
        seen_titles = set()
        
        for headline in all_headlines:
            title_key = headline['title'][:50].lower()
            if title_key not in seen_titles and len(headline['title']) > 10:
                seen_titles.add(title_key)
                unique_headlines.append(headline)
        
        unique_headlines.sort(key=lambda x: x['date'], reverse=True)
        logger.info(f"Total unique articles: {len(unique_headlines)} for {symbol}")
        
        # Return real news if sufficient, otherwise fallback
        if len(unique_headlines) >= 3:
            return unique_headlines[:20]
        else:
            return self._generate_fallback_headlines(symbol)
    
    def _generate_fallback_headlines(self, symbol):
        """Generate fallback headlines when APIs fail"""
        fallback_headlines = [
            f"{symbol} maintains steady performance in current market conditions",
            f"Market analysts continue monitoring {symbol} developments",
            f"{symbol} trading reflects broader market sentiment patterns"
        ]
        
        return [{
            'title': headline,
            'date': datetime.now() - timedelta(days=i),
            'source': 'Market Context',
            'type': 'fallback'
        } for i, headline in enumerate(fallback_headlines)]
    
    def analyze_financial_sentiment(self, headlines_data):
        """Analyze financial sentiment with enhanced methods"""
        if not headlines_data:
            return {
                'sentiment_score': 0.0,
                'confidence': 0.3,
                'article_count': 0,
                'impact_assessment': 'low'
            }
        
        sentiment_scores = []
        confidence_scores = []
        
        for article in headlines_data:
            title = article['title']
            article_type = article.get('type', 'unknown')
            
            # Use API sentiment if available
            if article_type == 'alpha_vantage' and 'sentiment_score' in article:
                sentiment = float(article['sentiment_score'])
                confidence = 0.8
            else:
                sentiment = self.analyze_single_headline(title)
                confidence = self._calculate_confidence(title)
            
            sentiment_scores.append(sentiment)
            confidence_scores.append(confidence)
        
        if not sentiment_scores:
            return {
                'sentiment_score': 0.0,
                'confidence': 0.3,
                'article_count': 0,
                'impact_assessment': 'low'
            }
        
        # Weighted average
        weights = confidence_scores
        total_weight = sum(weights) if sum(weights) > 0 else 1.0
        weighted_sentiment = sum(s * w for s, w in zip(sentiment_scores, weights)) / total_weight
        
        avg_confidence = np.mean(confidence_scores)
        
        # Impact assessment
        if avg_confidence > 0.7:
            impact = 'high'
        elif avg_confidence > 0.5:
            impact = 'medium'
        else:
            impact = 'low'
        
        return {
            'sentiment_score': round(float(weighted_sentiment), 3),
            'confidence': round(float(avg_confidence), 3),
            'article_count': len(headlines_data),
            'impact_assessment': impact
        }
    
    def analyze_single_headline(self, headline):
        """Analyze sentiment of single headline"""
        if not headline:
            return 0.0
        
        headline_lower = headline.lower()
        sentiment = 0.0
        total_weight = 0.0
        
        for term, props in self.financial_terms.items():
            if term in headline_lower:
                weight = props['weight']
                if props['type'] == 'positive':
                    sentiment += weight
                elif props['type'] == 'negative':
                    sentiment -= weight
                total_weight += weight
        
        if total_weight == 0:
            try:
                sentiment = TextBlob(headline).sentiment.polarity
            except Exception:
                sentiment = 0.0
        else:
            sentiment = sentiment / total_weight
        
        return max(-1.0, min(1.0, sentiment))
    
    def _calculate_confidence(self, headline):
        """Calculate confidence based on financial terms"""
        headline_lower = headline.lower()
        term_count = sum(1 for term in self.financial_terms.keys() if term in headline_lower)
        
        if term_count >= 2:
            return 0.8
        elif term_count >= 1:
            return 0.6
        else:
            return 0.4


class ProperFinancialPredictor:
    """Financial predictor using proper methodology"""
    
    def __init__(self, symbol, prediction_horizon=5):
        self.symbol = symbol.upper()
        self.prediction_horizon = prediction_horizon
        
        self.model = RandomForestRegressor(
            n_estimators=100,
            max_depth=8,
            min_samples_split=10,
            random_state=42,
            n_jobs=-1
        )
        
        self.feature_scaler = StandardScaler()
        self.sentiment_analyzer = FinancialSentimentAnalyzer()
        self.is_trained = False
        self.feature_names = []
        
        logger.info(f"Created financial predictor for {self.symbol}")
    
    def fetch_financial_data(self, period="2y"):
        """Fetch comprehensive financial data"""
        try:
            logger.info(f"Fetching data for {self.symbol}")
            
            ticker = yf.Ticker(self.symbol)
            data = ticker.history(period=period, interval='1d')
            
            if data.empty:
                raise ValueError(f"No data found for {self.symbol}")
            
            # Calculate returns
            data['Returns'] = data['Close'].pct_change()
            
            # Add technical indicators
            data['SMA_10'] = data['Close'].rolling(10).mean()
            data['SMA_20'] = data['Close'].rolling(20).mean()
            data['RSI'] = self._calculate_rsi(data['Close'])
            data['Volatility_20'] = data['Returns'].rolling(20).std()
            data['Volume_ratio'] = data['Volume'] / data['Volume'].rolling(20).mean()
            
            # Price features
            data['Price_range'] = (data['High'] - data['Low']) / data['Close']
            data['Open_close_ratio'] = data['Open'] / data['Close'].shift(1)
            
            # Lag features
            for lag in [1, 2, 3]:
                data[f'Returns_lag_{lag}'] = data['Returns'].shift(lag)
            
            # Get news sentiment
            news_data = self.sentiment_analyzer.get_news_multi_source_real_apis(self.symbol)
            sentiment_analysis = self.sentiment_analyzer.analyze_financial_sentiment(news_data)
            
            # Add sentiment features
            current_sentiment = sentiment_analysis['sentiment_score']
            data['Sentiment'] = current_sentiment
            data['Sentiment_confidence'] = sentiment_analysis['confidence']
            
            # Clean data
            data = data.dropna()
            
            if len(data) < 100:
                raise ValueError(f"Insufficient data: {len(data)} rows")
            
            logger.info(f"Data prepared: {len(data)} samples")
            return data, sentiment_analysis
            
        except Exception as e:
            logger.error(f"Error fetching data: {e}")
            raise
    
    def _calculate_rsi(self, prices, window=14):
        """Calculate RSI"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        return rsi.fillna(50)
    
    def prepare_features(self, data):
        """Prepare features for training"""
        feature_columns = [
            'SMA_10', 'SMA_20', 'RSI', 'Volatility_20', 'Volume_ratio',
            'Price_range', 'Open_close_ratio',
            'Returns_lag_1', 'Returns_lag_2', 'Returns_lag_3',
            'Sentiment', 'Sentiment_confidence'
        ]
        
        available_features = [col for col in feature_columns if col in data.columns]
        
        X = data[available_features].values
        y = data['Returns'].values
        
        # Remove NaN
        valid_mask = ~(np.isnan(X).any(axis=1) | np.isnan(y))
        X = X[valid_mask]
        y = y[valid_mask]
        
        self.feature_names = available_features
        logger.info(f"Features prepared: {len(available_features)} features, {X.shape[0]} samples")
        
        return X, y
    
    def train_model(self, data):
        """Train model with time series validation"""
        try:
            logger.info(f"Training model for {self.symbol}")
            
            X, y = self.prepare_features(data)
            
            # Time series cross-validation
            tscv = TimeSeriesSplit(n_splits=3)
            train_scores = []
            test_scores = []
            
            for train_idx, test_idx in tscv.split(X):
                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]
                
                X_train_scaled = self.feature_scaler.fit_transform(X_train)
                X_test_scaled = self.feature_scaler.transform(X_test)
                
                self.model.fit(X_train_scaled, y_train)
                
                train_score = self.model.score(X_train_scaled, y_train)
                test_score = self.model.score(X_test_scaled, y_test)
                
                train_scores.append(train_score)
                test_scores.append(test_score)
            
            # Final training
            X_scaled = self.feature_scaler.fit_transform(X)
            self.model.fit(X_scaled, y)
            self.is_trained = True
            
            # Feature importance
            feature_importance = dict(zip(self.feature_names, self.model.feature_importances_))
            top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:3]
            
            avg_train_r2 = np.mean(train_scores)
            avg_test_r2 = np.mean(test_scores)
            
            # Directional accuracy
            final_pred = self.model.predict(X_scaled)
            directional_accuracy = np.mean(np.sign(y) == np.sign(final_pred)) * 100
            
            logger.info(f"Training complete - Test R²: {avg_test_r2:.4f}, Directional: {directional_accuracy:.1f}%")
            
            return {
                'avg_train_r2': avg_train_r2,
                'avg_test_r2': avg_test_r2,
                'directional_accuracy': directional_accuracy,
                'feature_importance': feature_importance,
                'top_features': top_features
            }
            
        except Exception as e:
            logger.error(f"Training error: {e}")
            raise
    
    def predict_returns(self, data, days=None):
        """Predict returns"""
        if not self.is_trained:
            raise ValueError("Model not trained")
        
        if days is None:
            days = self.prediction_horizon
        
        try:
            logger.info(f"Predicting returns for {self.symbol}")
            
            X, _ = self.prepare_features(data)
            latest_features = X[-1:]
            latest_scaled = self.feature_scaler.transform(latest_features)
            
            predicted_return = self.model.predict(latest_scaled)[0]
            current_price = float(data['Close'].iloc[-1])
            daily_volatility = data['Returns'].std()
            
            predictions = []
            dates = []
            
            cumulative_return = 0
            
            for i in range(1, days + 1):
                pred_date = data.index[-1] + pd.Timedelta(days=i)
                dates.append(pred_date.strftime('%Y-%m-%d'))
                
                if i == 1:
                    daily_return = predicted_return
                else:
                    daily_return = predicted_return * (0.8 ** (i-1))
                
                daily_return = np.clip(daily_return, -0.05, 0.05)
                cumulative_return += daily_return
                predicted_price = current_price * (1 + cumulative_return)
                predictions.append(round(float(predicted_price), 2))
            
            # Confidence intervals
            confidence_intervals = []
            for i, pred in enumerate(predictions):
                vol_factor = daily_volatility * np.sqrt(i + 1) * 1.96
                lower = round(pred * (1 - vol_factor), 2)
                upper = round(pred * (1 + vol_factor), 2)
                confidence_intervals.append([lower, upper])
            
            return {
                'current_price': round(current_price, 2),
                'predicted_return': round(float(predicted_return), 6),
                'predictions': predictions,
                'dates': dates,
                'confidence_intervals': confidence_intervals,
                'next_day_details': {
                    'predicted_price': predictions[0],
                    'expected_return_pct': round(float(predicted_return * 100), 3),
                    'price_change': round(predictions[0] - current_price, 2)
                }
            }
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            raise


# Global objects
predictors = {}
sentiment_analyzer = FinancialSentimentAnalyzer()

# Flask Routes
@app.route('/health', methods=['GET'])
def health_check():
    """Health check"""
    return jsonify({
        'status': 'healthy',
        'service': 'MarketSense ML Service v3 - Real API Integration',
        'version': '3.0.0',
        'timestamp': datetime.now().isoformat()
    })

@app.route('/predict/<symbol>', methods=['POST'])
def predict_financial_returns(symbol):
    """Predict returns with real news integration"""
    try:
        data = request.get_json() or {}
        days = min(data.get('days', 5), 30)
        
        logger.info(f"Prediction request for {symbol} - {days} days")
        
        predictor = ProperFinancialPredictor(symbol, prediction_horizon=days)
        stock_data, sentiment_summary = predictor.fetch_financial_data(period="2y")
        training_results = predictor.train_model(stock_data)
        predictions = predictor.predict_returns(stock_data, days)
        
        result = {
            'success': True,
            'symbol': symbol.upper(),
            'model_type': 'Random Forest Financial Returns Prediction',
            'current_price': predictions['current_price'],
            'predictions': {
                'prices': predictions['predictions'],
                'dates': predictions['dates'],
                'confidence_intervals': predictions['confidence_intervals']
            },
            'sentiment_analysis': sentiment_summary,
            'next_day_forecast': predictions['next_day_details'],
            'model_performance': {
                'avg_train_r2': training_results['avg_train_r2'],
                'avg_test_r2': training_results['avg_test_r2'],
                'directional_accuracy_pct': training_results['directional_accuracy'],
                'top_features': [f[0] for f in training_results['top_features']]
            },
            'data_quality': {
                'training_samples': len(stock_data),
                'news_articles': sentiment_summary['article_count'],
                'features_used': len(predictor.feature_names)
            },
            'timestamp': datetime.now().isoformat()
        }
        
        logger.info(f"Prediction completed for {symbol}")
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({
            'success': False,
            'error': str(e),
            'symbol': symbol.upper()
        }), 500

@app.route('/sentiment/<symbol>', methods=['GET'])
def analyze_sentiment(symbol):
    """Analyze sentiment with real APIs"""
    try:
        news_data = sentiment_analyzer.get_news_multi_source_real_apis(symbol, days_back=14)
        analysis = sentiment_analyzer.analyze_financial_sentiment(news_data)
        
        result = {
            'success': True,
            'symbol': symbol.upper(),
            'sentiment_analysis': analysis,
            'recent_headlines': [article['title'] for article in news_data[:5]],
            'news_sources': list(set([article['source'] for article in news_data])),
            'timestamp': datetime.now().isoformat()
        }
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Sentiment error: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/test', methods=['GET'])
def test_service():
    """Test endpoint"""
    return jsonify({
        'status': 'Financial ML Service v3.0 operational',
        'methodology': 'Returns prediction with real news APIs',
        'apis_integrated': ['Yahoo Finance', 'Alpha Vantage', 'Finnhub'],
        'timestamp': datetime.now().isoformat()
    })

@app.route('/market-data/<symbol>', methods=['GET'])
def get_market_data(symbol):
    """Get market data"""
    try:
        ticker = yf.Ticker(symbol)
        data = ticker.history(period="1d", interval="1m")
        
        if data.empty:
            return jsonify({'success': False, 'error': f'No data found for {symbol}'}), 404
        
        current_price = round(float(data['Close'].iloc[-1]), 2)
        open_price = round(float(data['Open'].iloc[0]), 2)
        change_pct = round((current_price - open_price) / open_price * 100, 2)
        
        return jsonify({
            'success': True,
            'symbol': symbol.upper(),
            'current_price': current_price,
            'change_pct': change_pct,
            'volume': int(data['Volume'].sum()),
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    logger.info("🚀 Starting MarketSense ML Service v3.0")
    logger.info("Real API Integration: Alpha Vantage + Finnhub + Yahoo Finance")
    logger.info("Methodology: Financial returns prediction with news sentiment")
    
    app.run(debug=False, host='0.0.0.0', port=5001, threaded=True)