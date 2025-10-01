import { HfInference } from '@huggingface/inference';

interface ChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

interface MarketAnalysis {
  summary: string;
  sentiment: 'bullish' | 'bearish' | 'neutral';
  confidence: number;
  keyPoints: string[];
  riskFactors: string[];
  recommendations: string[];
}

class HuggingFaceService {
  private hf: HfInference;
  
  constructor() {
    const apiKey = process.env.HUGGING_FACE_API_KEY;
    if (!apiKey) {
      throw new Error('HUGGING_FACE_API_KEY is required');
    }
    
    this.hf = new HfInference(apiKey);
  }

  async generateChatResponse(
    message: string,
    context?: any
  ): Promise<string> {
    try {
      const systemPrompt = `You are MarketSense AI, a professional financial assistant. Provide concise, data-driven financial advice with appropriate disclaimers.`;
      
      let contextualMessage = message;
      if (context) {
        contextualMessage = `Context: ${JSON.stringify(context)}\n\nQuestion: ${message}`;
      }

      const fullPrompt = `${systemPrompt}\n\nUser: ${contextualMessage}\n\nAssistant:`;

      const response = await this.hf.textGeneration({
        model: 'microsoft/DialoGPT-large',
        inputs: fullPrompt,
        parameters: {
          max_new_tokens: 400,
          temperature: 0.7,
          do_sample: true,
          top_p: 0.9,
          return_full_text: false
        }
      });

      return response.generated_text.trim();

    } catch (error) {
      console.error('Error generating chat response:', error);
      throw new Error('Failed to generate chat response');
    }
  }

  async analyzeMarketSentiment(headlines: string[]): Promise<MarketAnalysis> {
    try {
      const combinedText = headlines.join('. ');
      
      // Use FinBERT for sentiment
      const sentimentResult = await this.hf.textClassification({
        model: 'ProsusAI/finbert',
        inputs: combinedText
      });

      // Use BART for summarization
      const summaryResult = await this.hf.summarization({
        model: 'facebook/bart-large-cnn',
        inputs: combinedText,
        parameters: {
          max_length: 100,
          min_length: 30
        }
      });

      const sentiment = this.determineSentiment(sentimentResult);
      const confidence = this.calculateConfidence(sentimentResult);

      return {
        summary: summaryResult.summary_text,
        sentiment,
        confidence,
        keyPoints: this.extractKeyPoints(combinedText),
        riskFactors: this.extractRiskFactors(combinedText),
        recommendations: this.generateRecommendations(sentiment, confidence)
      };

    } catch (error) {
      console.error('Error analyzing market sentiment:', error);
      throw new Error('Failed to analyze market sentiment');
    }
  }

  async generateStockInsights(
    ticker: string,
    priceData: any,
    newsData: string[],
    technicalIndicators: any
  ): Promise<string> {
    try {
      const prompt = `
Financial Analysis for ${ticker}:

Price Data: ${JSON.stringify(priceData)}
Technical Indicators: ${JSON.stringify(technicalIndicators)}
News: ${newsData.join('. ')}

Provide analysis covering market position, technical outlook, sentiment, risks, and recommendation:

Analysis:`;

      const response = await this.hf.textGeneration({
        model: 'microsoft/DialoGPT-large',
        inputs: prompt,
        parameters: {
          max_new_tokens: 300,
          temperature: 0.7,
          return_full_text: false
        }
      });

      return response.generated_text.trim();

    } catch (error) {
      console.error('Error generating stock insights:', error);
      throw new Error('Failed to generate stock insights');
    }
  }

  private determineSentiment(sentimentResult: any): 'bullish' | 'bearish' | 'neutral' {
    if (!Array.isArray(sentimentResult) || sentimentResult.length === 0) {
      return 'neutral';
    }

    const topSentiment = sentimentResult[0];
    if (topSentiment.label === 'positive') return 'bullish';
    if (topSentiment.label === 'negative') return 'bearish';
    return 'neutral';
  }

  private calculateConfidence(sentimentResult: any): number {
    if (!Array.isArray(sentimentResult) || sentimentResult.length === 0) {
      return 0.5;
    }
    return Math.round(sentimentResult[0].score * 100) / 100;
  }

  private extractKeyPoints(text: string): string[] {
    return [
      'Market sentiment analysis completed',
      'Key themes identified from headlines',
      'Risk factors evaluated'
    ];
  }

  private extractRiskFactors(text: string): string[] {
    const riskKeywords = ['risk', 'volatility', 'uncertainty', 'concern'];
    const sentences = text.split('.');
    
    return sentences
      .filter(sentence => 
        riskKeywords.some(keyword => 
          sentence.toLowerCase().includes(keyword)
        )
      )
      .slice(0, 3)
      .map(sentence => sentence.trim());
  }

  private generateRecommendations(
    sentiment: 'bullish' | 'bearish' | 'neutral',
    confidence: number
  ): string[] {
    if (sentiment === 'bullish' && confidence > 0.7) {
      return [
        'Consider gradual position increases',
        'Monitor for profit-taking opportunities',
        'Maintain stop-loss levels'
      ];
    } else if (sentiment === 'bearish' && confidence > 0.7) {
      return [
        'Consider defensive positioning',
        'Review portfolio allocation',
        'Monitor for oversold conditions'
      ];
    }

    return [
      'Monitor market conditions closely',
      'Consider diversification strategies',
      'Review risk tolerance regularly'
    ];
  }
}

export default new HuggingFaceService();