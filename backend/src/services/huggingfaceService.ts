import { HfInference } from '@huggingface/inference';
import logger from '../utils/logger';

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

interface PortfolioAnalysis {
  overallScore: number;
  diversificationScore: number;
  riskLevel: 'low' | 'medium' | 'high';
  recommendations: string[];
  strengths: string[];
  weaknesses: string[];
}

class HuggingFaceService {
  private hf: HfInference;
  private conversationHistory: Map<string, ChatMessage[]> = new Map();
  
  constructor() {
    const apiKey = process.env.HUGGING_FACE_API_KEY;
    if (!apiKey) {
      throw new Error('HUGGING_FACE_API_KEY is required');
    }
    
    this.hf = new HfInference(apiKey);
    logger.info('HuggingFace service initialized successfully');
  }

  /**
   * Generate chat response using Llama or other chat models
   */
  async generateChatResponse(
    message: string,
    conversationId: string = 'default',
    context?: any
  ): Promise<string> {
    try {
      // Get or create conversation history
      let history = this.conversationHistory.get(conversationId) || [];
      
      // Add system prompt for financial context
      if (history.length === 0) {
        const systemPrompt: ChatMessage = {
          role: 'system',
          content: `You are MarketSense AI, a professional financial assistant specialized in stock market analysis, portfolio management, and investment insights. You provide accurate, data-driven advice while emphasizing risk management. Keep responses concise but informative. Always include relevant disclaimers about financial advice.`
        };
        history.push(systemPrompt);
      }

      // Add context if provided
      let contextualMessage = message;
      if (context) {
        contextualMessage = `Context: ${JSON.stringify(context, null, 2)}\n\nUser Question: ${message}`;
      }

      // Add user message
      const userMessage: ChatMessage = {
        role: 'user',
        content: contextualMessage
      };
      history.push(userMessage);

      // Keep only last 10 messages to manage token limits
      if (history.length > 10) {
        history = [history[0], ...history.slice(-9)]; // Keep system prompt + last 9
      }

      // Format messages for the API
      const formattedMessages = history.map(msg => `${msg.role}: ${msg.content}`).join('\n');

      // Use text generation model
      const response = await this.hf.textGeneration({
        model: 'microsoft/DialoGPT-large',
        inputs: formattedMessages + '\nassistant:',
        parameters: {
          max_new_tokens: 500,
          temperature: 0.7,
          do_sample: true,
          top_p: 0.9,
          repetition_penalty: 1.1,
          return_full_text: false
        }
      });

      const assistantResponse = response.generated_text.trim();

      // Add assistant response to history
      const assistantMessage: ChatMessage = {
        role: 'assistant',
        content: assistantResponse
      };
      history.push(assistantMessage);

      // Update conversation history
      this.conversationHistory.set(conversationId, history);

      logger.info(`Generated chat response for conversation ${conversationId}`);
      return assistantResponse;

    } catch (error) {
      logger.error('Error generating chat response:', error);
      throw new Error('Failed to generate chat response');
    }
  }

  /**
   * Analyze market sentiment from news headlines
   */
  async analyzeMarketSentiment(headlines: string[]): Promise<MarketAnalysis> {
    try {
      const combinedText = headlines.join('. ');
      
      // Use FinBERT for financial sentiment analysis
      const sentimentResult = await this.hf.textClassification({
        model: 'ProsusAI/finbert',
        inputs: combinedText
      });

      // Use summarization model for key insights
      const summaryResult = await this.hf.summarization({
        model: 'facebook/bart-large-cnn',
        inputs: combinedText,
        parameters: {
          max_length: 100,
          min_length: 30
        }
      });

      // Determine overall sentiment
      const sentiment = this.determineSentiment(sentimentResult);
      const confidence = this.calculateConfidence(sentimentResult);

      // Extract key points using text generation
      const keyPointsPrompt = `Analyze these financial headlines and extract 3-5 key market insights:\n${combinedText}\n\nKey insights:`;
      
      const keyPointsResult = await this.hf.textGeneration({
        model: 'microsoft/DialoGPT-large',
        inputs: keyPointsPrompt,
        parameters: {
          max_new_tokens: 200,
          temperature: 0.5
        }
      });

      const keyPoints = this.extractKeyPoints(keyPointsResult.generated_text);

      return {
        summary: summaryResult.summary_text,
        sentiment,
        confidence,
        keyPoints,
        riskFactors: this.extractRiskFactors(combinedText),
        recommendations: this.generateRecommendations(sentiment, confidence)
      };

    } catch (error) {
      logger.error('Error analyzing market sentiment:', error);
      throw new Error('Failed to analyze market sentiment');
    }
  }

  /**
   * Analyze portfolio performance and provide recommendations
   */
  async analyzePortfolio(portfolioData: any): Promise<PortfolioAnalysis> {
    try {
      const portfolioPrompt = `
Analyze this investment portfolio and provide professional insights:

Portfolio Data:
${JSON.stringify(portfolioData, null, 2)}

Please provide:
1. Overall portfolio score (0-100)
2. Diversification score (0-100)  
3. Risk level assessment
4. Top 3 recommendations
5. Portfolio strengths
6. Areas for improvement

Analysis:`;

      const response = await this.hf.textGeneration({
        model: 'microsoft/DialoGPT-large',
        inputs: portfolioPrompt,
        parameters: {
          max_new_tokens: 400,
          temperature: 0.6
        }
      });

      return this.parsePortfolioAnalysis(response.generated_text, portfolioData);

    } catch (error) {
      logger.error('Error analyzing portfolio:', error);
      throw new Error('Failed to analyze portfolio');
    }
  }

  /**
   * Generate financial insights for a specific stock
   */
  async generateStockInsights(
    ticker: string,
    priceData: any,
    newsData: string[],
    technicalIndicators: any
  ): Promise<string> {
    try {
      const prompt = `
As a financial analyst, provide insights for ${ticker}:

Recent Price Data: ${JSON.stringify(priceData)}
Technical Indicators: ${JSON.stringify(technicalIndicators)}
Recent News: ${newsData.join('. ')}

Provide a concise analysis covering:
- Current market position
- Technical outlook
- Sentiment analysis
- Key risk factors
- Investment recommendation

Analysis:`;

      const response = await this.hf.textGeneration({
        model: 'microsoft/DialoGPT-large',
        inputs: prompt,
        parameters: {
          max_new_tokens: 300,
          temperature: 0.7
        }
      });

      return response.generated_text.trim();

    } catch (error) {
      logger.error('Error generating stock insights:', error);
      throw new Error('Failed to generate stock insights');
    }
  }

  /**
   * Clear conversation history for a specific ID
   */
  clearConversation(conversationId: string): void {
    this.conversationHistory.delete(conversationId);
    logger.info(`Cleared conversation history for ${conversationId}`);
  }

  /**
   * Get available models
   */
  async getAvailableModels(): Promise<string[]> {
    return [
      'microsoft/DialoGPT-large',
      'ProsusAI/finbert',
      'facebook/bart-large-cnn',
      'microsoft/DialoGPT-medium'
    ];
  }

  // Private helper methods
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
    const points = text.split('\n')
      .filter(line => line.trim().length > 0)
      .map(line => line.replace(/^\d+\.\s*/, '').trim())
      .filter(line => line.length > 10)
      .slice(0, 5);

    return points.length > 0 ? points : [
      'Market sentiment analysis complete',
      'Mixed signals from recent headlines',
      'Monitor for further developments'
    ];
  }

  private extractRiskFactors(text: string): string[] {
    const riskKeywords = ['risk', 'volatility', 'uncertainty', 'concern', 'decline', 'fall'];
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
    const baseRecommendations = [
      'Monitor market conditions closely',
      'Consider diversification strategies',
      'Review risk tolerance regularly'
    ];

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

    return baseRecommendations;
  }

  private parsePortfolioAnalysis(response: string, portfolioData: any): PortfolioAnalysis {
    // Simple parsing - in production, you'd want more sophisticated parsing
    return {
      overallScore: 75, // Calculate based on actual portfolio metrics
      diversificationScore: 60,
      riskLevel: 'medium',
      recommendations: [
        'Increase diversification across sectors',
        'Consider adding defensive stocks',
        'Monitor correlation between holdings'
      ],
      strengths: [
        'Good mix of growth and value stocks',
        'Reasonable allocation sizes'
      ],
      weaknesses: [
        'High correlation between some positions',
        'Limited international exposure'
      ]
    };
  }
}

export default new HuggingFaceService();